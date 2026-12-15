// src/core/glm_ablate.cu - refusal ablation on Maya's GLM engine (see glm_ablate.hpp): the projection kernel, the
// direction's load onto every part of the split, and the per-conversation switch.
#include "glm_ablate.hpp"

#include "maya/core/glm_model.hpp"

#include "ablate_capture.hpp"         // (MAYA_ABLATE_CAPTURE: the direction fitting's read-out)
#include "../mm3/mm3_ablate.hpp"   // (the control vector loader maya-mm3 uses: the same direction files)

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace maya::core {

namespace glmabl {

namespace {
constexpr int kThreads = 256;

__global__ void __launch_bounds__(kThreads) project_out_kernel(float* __restrict__ y, const float* __restrict__ r,
                                                               float scale, int dim, int k) {
    __shared__ float red[kThreads];
    y += (size_t) blockIdx.x * (size_t) dim;
    for (int i = 0; i < k; ++i, r += dim) {
        float d = 0.0f;
        for (int e = threadIdx.x; e < dim; e += kThreads) d += r[e] * y[e];
        red[threadIdx.x] = d;
        __syncthreads();
        for (int o = kThreads / 2; o > 0; o >>= 1) {   // same fixed tree for each direction
            if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o];
            __syncthreads();
        }
        const float a = scale * red[0];
        for (int e = threadIdx.x; e < dim; e += kThreads) y[e] -= a * r[e];
        if (i + 1 < k) __syncthreads();   // all warps have read red[0] before the next dot reuses it
    }
}
}  // namespace

void project_out(float* y, const float* r, float scale, int dim, int T, void* stream, int k) {
    if (T <= 0 || y == nullptr || r == nullptr) return;
    project_out_kernel<<<T, kThreads, 0, (cudaStream_t) stream>>>(y, r, scale, dim, k);
}

}  // namespace glmabl

bool Glm5Model::ablate_raw_load(std::string& err) {
    if (g_.arch != GlmArch::Glm5Next) return true;
    // maya aliases STRATA_* at startup. Also accept the original names in standalone model tests.
    const auto env = [](const char* name, const char* legacy) {
        const char* v = std::getenv(name);
        if (!v) v = std::getenv(legacy);
        return v ? v : "";
    };
    // As in the original patch the environment is fixed at startup. Parallel and sequential split
    // loaders share one immutable host table, including the decision to skip a bad file.
    static const std::string path = env("MAYA_GLM_ABLATE", "STRATA_GLM_ABLATE");
    if (path.empty()) return true;
    const bool lead = part_ == 0 && tp_.rank == 0;
    static const auto r = [&] {
        std::ifstream in(path, std::ios::binary);
        return glmabl::read_raw(in, g_.n_embd, g_.n_layers,
                                env("MAYA_GLM_ABLATE_LAYERS", "STRATA_GLM_ABLATE_LAYERS"),
                                env("MAYA_GLM_ABLATE_SCALE", "STRATA_GLM_ABLATE_SCALE"));
    }();
    if (r.values.empty() || r.dim != g_.n_embd || (!r.active.empty() && r.active.size() != (size_t) g_.n_layers)) {
        if (lead) std::fprintf(stderr, "glm ablate: cannot read %s or invalid shape/scale - ablation OFF\n", path.c_str());
        return true;
    }
    const size_t bytes = r.values.size() * sizeof(float);
    if (cudaMalloc(&abl_raw_, bytes) != cudaSuccess ||
        cudaMemcpy(abl_raw_, r.values.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "glm ablate: direction upload failed on CUDA" + std::to_string(dev_);
        return false;
    }
    abl_k_ = r.k;
    abl_raw_scale_ = r.scale;
    abl_layers_ = r.active;
    if (lead)
        std::fprintf(stderr, "glm ablate: %zu values from %s (norm^2 %.4f), %s, L=%zu, K=%d, scale %g\n",
                     r.values.size(), path.c_str(), r.norm2, r.active.empty() ? "block outputs" : "per layer",
                     r.active.size(), r.k, r.scale);
    return true;
}

void Glm5Model::ablate_outputs(float* y, int T, cudaStream_t s) const {
    if (abl_raw_ && abl_layers_.empty())
        glmabl::project_out(y, abl_raw_, abl_raw_scale_, g_.n_embd, T, s, abl_k_);
}

// Project both operands before the FFN write. The mHC update is linear in them, even when fused
// with the next layer's read. At a split the last write belongs to the sending part.
void Glm5Model::ablate_layer(int il, float* ffn, float* residual, int T, cudaStream_t s) const {
    if ((size_t) il >= abl_layers_.size() || !abl_layers_[(size_t) il]) return;
    const float* v = abl_raw_ + (size_t) il * abl_k_ * g_.n_embd;
    glmabl::project_out(ffn, v, abl_raw_scale_, g_.n_embd, T, s, abl_k_);
    glmabl::project_out(residual, v, abl_raw_scale_, g_.n_embd, T * g_.hc, s, abl_k_);
}

bool Glm5Model::ablate_load(const std::string& path, int layer, float scale, bool on, std::string& err) {
    std::vector<float> r;
    std::string what;
    if (!mm3::ablate::load(path, layer, g_.n_embd, scale, r, what, err, "maya's GLM engine")) return false;
    int dev0 = 0;
    cudaGetDevice(&dev0);
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {   // (a copy on every part's card)
        cudaSetDevice(m->dev_);
        if (m->abl_r_ == nullptr && cudaMalloc(&m->abl_r_, r.size() * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            m->abl_r_ = nullptr;
            cudaSetDevice(dev0);
            err = "--ablate: the direction (" + std::to_string(r.size() * sizeof(float)) + " bytes) did not fit on CUDA" +
                  std::to_string(m->dev_);
            return false;
        }
        if (cudaMemcpy(m->abl_r_, r.data(), r.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaSetDevice(dev0);
            err = "--ablate: the direction's copy to CUDA" + std::to_string(m->dev_) + " failed";
            return false;
        }
        m->abl_scale_ = scale;
        m->abl_on_.assign((size_t) std::max(1, m->seq_count()), on ? 1 : 0);
    }
    cudaSetDevice(dev0);
    abl_what_ = "glm: " + what;
    return true;
}

void Glm5Model::set_ablate_seq(int sq, bool on) {
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get())
        if (sq >= 0 && sq < (int) m->abl_on_.size()) m->abl_on_[(size_t) sq] = on ? 1 : 0;
}

void Glm5Model::ablate(float* y, int T, cudaStream_t s) const {
    ablate_outputs(y, T, s);
    if (T <= 0 || !abl_seq_on(cur_seq_)) return;
    if (ablcap::on()) return ablcap::put(y, T, g_.n_embd, s);   // (a fitting run: read out, not projected)
    glmabl::project_out(y, abl_r_, abl_scale_, g_.n_embd, T, s);
}

void Glm5Model::ablate_runs(float* y, const int* seqs, int n, cudaStream_t s) const {
    ablate_outputs(y, n, s);
    if (abl_r_ == nullptr || n <= 0) return;
    uint8_t on[64] = {};
    const int k = std::min(n, 64);
    bool any = false;
    for (int i = 0; i < k; ++i) {
        on[i] = abl_seq_on(seqs[i]) ? 1 : 0;
        any = any || on[i] != 0;
    }
    if (!any) return;
    const int E = g_.n_embd;
    for (const auto& ru : glmabl::runs(on, k))
        glmabl::project_out(y + (size_t) ru.first * E, abl_r_, abl_scale_, E, ru.second - ru.first, s);
}

}  // namespace maya::core

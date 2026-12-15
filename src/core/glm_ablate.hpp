// src/core/glm_ablate.hpp - refusal ablation on Maya's GLM engine (GLM-5.3-Flash's mHC and GLM-5.3's plain residual):
// a unit direction r ([n_embd], --ablate FILE: a control vector, the same files as maya-mm3's, mm3_ablate.hpp) that
// every residual write loses, y <- y - s r (r . y), on each layer's mixer output and FFN output right before it joins
// the residual (the mHC write half - gf::hc / hc_rows / hc_post / glm_hc_post / gb::hc_update - or the plain add -
// res_read / res_close / res_rows / add_rows).  Per conversation (Glm5Model::abl_on_, GEN ablate=0|1,
// --ablate-default): a step of several conversations' rows projects the runs of rows that ask, a launch a run, each
// row the same bits as one launch over all of them (a block a row, nothing shared between rows).  Nothing projects:
// no launch, the path as without --ablate.  The draft heads (the NextN / MTP block, DFlash) propose only and are left
// as they are: the main layers' verify projects, so the kept tokens are the ablated model's.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <istream>
#include <utility>
#include <vector>

namespace maya::core::glmabl {

// alesha-pro's STRATA_GLM_ABLATE format. Keep the supplied directions and their order exactly as stored.
struct RawDirections {
    std::vector<float> values;
    std::vector<uint8_t> active;   // empty for block outputs
    int dim = 0, k = 0;
    float scale = 1.0f;
    double norm2 = 0.0;
};

inline RawDirections read_raw(std::istream& in, int dim, int trunk, const char* layers, const char* scale) {
    RawDirections r;
    char* end = nullptr;
    int n = 0;
    if (layers && *layers) {
        const long l = std::strtol(layers, &end, 10);
        if (*end || (l != 0 && l != trunk)) return {};
        n = (int) l;
    }
    if (scale && *scale) {
        r.scale = std::strtof(scale, &end);
        if (*end || !std::isfinite(r.scale)) return {};
    }
    in.seekg(0, std::ios::end);
    const std::streamoff bytes = in.tellg();
    const std::streamoff unit = (std::streamoff) sizeof(float) * dim * (n ? n : 1);
    if (unit <= 0 || bytes <= 0 || bytes % unit || bytes / unit > dim) return {};
    r.dim = dim;
    r.k = (int) (bytes / unit);
    r.values.resize((size_t) bytes / sizeof(float));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(r.values.data()), bytes)) return {};
    r.active.resize((size_t) n);
    const size_t stride = (size_t) r.k * dim;
    for (size_t i = 0; i < r.values.size(); ++i) {
        const float x = r.values[i];
        if (!std::isfinite(x)) return {};
        r.norm2 += (double) x * x;
        if (n && x != 0.0f) r.active[i / stride] = 1;
    }
    return r;
}

/// The runs [first, end) of consecutive rows whose on[i] is set, in row order (none: empty - no launch).
inline std::vector<std::pair<int, int>> runs(const uint8_t* on, int n) {
    std::vector<std::pair<int, int>> out;
    for (int i = 0; i < n;) {
        if (on[i] == 0) { ++i; continue; }
        int j = i + 1;
        while (j < n && on[j] != 0) ++j;
        out.emplace_back(i, j);
        i = j;
    }
    return out;
}

/// Apply y -= scale r (r . y) for k consecutive directions in order to each of T rows of width dim.
/// Each 256-thread block reduces one row in a fixed order, independent of T and the other rows.
/// `stream`: a cudaStream_t.  T <= 0: nothing.
void project_out(float* y, const float* r, float scale, int dim, int T, void* stream, int k = 1);

/// The CPU reference of one row: y -= s r (r . y), the dot accumulated in double (tests).
inline void project_row_ref(float* y, const float* r, float s, int dim) {
    double d = 0.0;
    for (int e = 0; e < dim; ++e) d += (double) r[e] * (double) y[e];
    for (int e = 0; e < dim; ++e) y[e] = (float) ((double) y[e] - (double) s * d * (double) r[e]);
}

}  // namespace maya::core::glmabl

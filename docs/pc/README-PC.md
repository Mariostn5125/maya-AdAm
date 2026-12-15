# Project Maya on a two-GPU Windows PC (branch pc-dual-gpu)

Fork of [mw00/project-maya](https://github.com/mw00/project-maya) v1.2.16, tuned for one PC:
RTX 4080 SUPER 16 GB (sm_89) + RTX 3080 20 GB (sm_86), PCIe 4.0 x8 each, no P2P; Ryzen 7 9800X3D; 128 GB DDR5-4800; Windows 11, CUDA 12.8.

## What this branch adds
- `MAYA_DS4_DOWN_EARLY=1` (maya-ds4): the GPU runs its routed down projections while it waits for the CPU lane. Same bits (`--down-early-check N`).
- `MAYA_DS4_STORE_ROUTE=1` (maya-ds4): drops unused next-gate predictions and publish launches when the RAM store covers the layer. Same bits (`--store-route-check N`).
- Decode CUDA graphs now replay on a layer split on Windows: the argument structs' padding is zeroed (the graph audit saw uninitialised bytes) and the hand-off flush no longer runs inside a capture. Use `MAYA_DS4_GRAPHS=1` with `DS4_COPY_IDLE=0`.
- `HY4_ABLATE` (maya-hy4): refusal-direction ablation (file format of alesha-pro/project-maya, branch hy4-flash), also on the two-GPU half path.
- `tools/pc/`: build scripts (CMAKE_CUDA_ARCHITECTURES=86;89) and slot config writers.

## Lessons for Windows multi-GPU
- Leave VRAM headroom: `--reserve-mib 1024` for maya-ds4. At 0 MiB free the RTX 3080 fell to about 1 tok/s; 768 cost 20 percent.
- `--tp 2` gave no decode gain over the layer split on this PC (no P2P, PCIe x8).

## DeepSeek-V4.1-Flash (Abiray GGUF), decode tok/s (2 warm-up answers, then the median of the last 3 of 5 answers of ~300 tokens)
| Setup | tok/s |
| --- | --- |
| one GPU, upstream build | 14 to 16 |
| two GPUs, layer split, reserve 1024, GRAPHS/HC_FUSE/ROUTE_FUSE | 29 to 31 |
| + DOWN_EARLY | 32 |
| + MAYA_DS4_RAM_SKIP_W=0.10 (changes answers slightly) | 33 to 35 |
| + graphs replaying (DS4_COPY_IDLE=0) + STORE_ROUTE (the slot config) | 32 to 35 (35.3 warm) |
| RAM_SKIP_W 0.14 | 36.5 |
Prompt reading: about 1100 to 1400 tok/s on 15k to 50k token prompts.

Details of each change: docs/pc/NOTES-M041.md.

## Other models on this PC (same bench)
| Model, engine | Setup | decode tok/s | prompt tok/s |
| --- | --- | --- | --- |
| Hy4-Flash Maya-S, maya-hy4 | upstream 1.1.70 build, RTX 4080 | 14 to 15 | 140 to 195 |
| | this fork, RTX 4080 | 16 to 19 | 140 to 180 |
| | this fork, RTX 3080 20 GB alone | 22 | 223 |
| | this fork, both GPUs (--tp 1 or 2) | 17 | 190 to 196 |
| GLM-5.3-Flash Maya-XS, maya | 1.1.53 build, RTX 4080 | 20 | 1359 |
| | this fork, RTX 4080 | 25.7 | 808 |
| | this fork, both GPUs (with or without MAYA_GLM_PREFILL_CALC) | 25.3 to 25.5 | 820 to 880 |
| | MAYA_GLM_EXPERT_HELPER=1 | did not start on Windows | |
| MiniMax-M3.1-Flash Maya-XS, maya-mm3 | RTX 4080 | 5.6 | 115 |
| | RTX 3080 | 7.6 | 119 |
| | both GPUs | 9.9 | 145 |

# Qwen4-35B-A3B phase 2

## 2026-12-04 M1 — multi-token verification complete

- The `q4_lite` CLI verifies proposals in windows of 2, 3 or 4. The existing verifier commits the accepted prefix. CPU IQ experts use the same dot product for lone and grouped tokens, so an unaccepted proposal cannot change that choice.
- On the RTX 4060 Laptop (8 GiB VRAM, 32 GB single-channel DDR5), CUDA 13.0 sm_89, UD-Q3_K_XL, resident experts, 12 pool workers, static VRAM cache and `--pcie-frac 0`, all six forced tests matched all 104 full logit rows bit for bit, including top-5 order, with and without injected rejections. Rejected proposals tested commits of 1, 2 and 3 tokens. Full-acceptance runs measured 54.26, 51.75 and 48.15 tok/s for widths 2, 3 and 4 with logit dumping enabled, compared with 38.13 tok/s at width 1. These runs used an answer file as the drafter.
- Flash-Next CUDA rebuilt with all 9,359 `generate.cpp` and all 136 `native_expert.cpp` machine-code sections byte-identical. No CUDA kernel source changed. Windows initially reported `strata generate: the embedding buffer failed` after the arena pin left 0.00 GiB free for the cache. `STRATA_ARENA_PIN_GIB=8` let the same resident expert run finish. Logs are in `build-qwen4/task3-m1-final.log` and `build-qwen4/task3-m1-final-*.err`.
- Next is M2, with batched prefill and a check of the handoff to the verifier.

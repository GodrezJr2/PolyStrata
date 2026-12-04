# Qwen4-35B-A3B phase 2

## 2026-12-04 M1 — multi-token verification complete

- The `q4_lite` CLI verifies proposals in windows of 2, 3 or 4. The existing verifier commits the accepted prefix. CPU IQ experts use the same dot product for lone and grouped tokens, so an unaccepted proposal cannot change that choice.
- On the RTX 4060 Laptop (8 GiB VRAM, 32 GB single-channel DDR5), CUDA 13.0 sm_89, UD-Q3_K_XL, resident experts, 12 pool workers, static VRAM cache and `--pcie-frac 0`, all six forced tests matched all 104 full logit rows bit for bit, including top-5 order, with and without injected rejections. Rejected proposals tested commits of 1, 2 and 3 tokens. Full-acceptance runs measured 54.26, 51.75 and 48.15 tok/s for widths 2, 3 and 4 with logit dumping enabled, compared with 38.13 tok/s at width 1. These runs used an answer file as the drafter.
- Flash-Next CUDA rebuilt with all 9,359 `generate.cpp` and all 136 `native_expert.cpp` machine-code sections byte-identical. No CUDA kernel source changed. Windows initially reported `strata generate: the embedding buffer failed` after the arena pin left 0.00 GiB free for the cache. `STRATA_ARENA_PIN_GIB=8` let the same resident expert run finish. Logs are in `build-qwen4/task3-m1-final.log` and `build-qwen4/task3-m1-final-*.err`.
- Next is M2, with batched prefill and a check of the handoff to the verifier.

## 2026-12-04 M2 ? batched prefill complete

- `q4_lite` can use the existing layer-batched prompt path with `--prefill 2048`. The GDN, HC, attention and expert buffers use the model's compiled dimensions. The M1 verifier reads any unbatched suffix and samples from the last prompt token.
- On the same Windows RTX 4060 Laptop, UD-Q3_K_XL resident experts, 12 workers and FP16 KV, prefill including cache refill measured 927.15 tok/s on 2,052 prompt tokens and 955.76 tok/s on 16,386. Peak device VRAM was 7,100 and 7,101 MiB. A 19-token batched prefix plus 8 single-token prompt rows produced a 512-token answer. Both generated `is_prime` functions passed all 10,021 integers from -20 through 10,000. The model exited 0. The Python log wrapper hit `UnicodeEncodeError: 'charmap' codec can't encode character '\\u221a'` when printing the saved answer.
- Both CUDA builds linked. All 2,993 host prefill code sections matched the Flash-Next baseline. All 49 CUDA code sections matched a fresh build of the original kernel source with the same toolchain. The earlier cached object differed in one GDN kernel even when rebuilt from the original source. HIP tooling was unavailable. Logs are in `build-qwen4/task3-m2-*.report`.
- Next is the Qwen4 MTP sidecar in the existing drafter and a 512-token decode benchmark.

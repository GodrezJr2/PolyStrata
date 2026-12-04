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

## 2026-12-04 M3 — MTP drafter (finished by Claude after Codex hit its usage limit)

- `tools/mtp_qwen4_rt.py` packs block 40 into an MTP runtime folder, from shard 1 (in-file, Q4_K experts, 500 MiB of VRAM) or from the Q8_0 sidecar `mtp-Qwen4-35B-A3B-Q8_0.gguf` (884 MiB). `MtpDrafter` reads the native expert layout from `experts.txt`, and the q4_lite CLI allows `--mtp` with `--spec 2..4`. The prompt loop feeds each prompt row to the drafter.
- On the RTX 4060 Laptop, a 512-token coding answer (85-token prompt, greedy decoding), resident experts, 12 pool workers and the in-file drafter with `--mtp-q4 head`:
  - With `--spec 3 --prefill 128 --adapt-every 8 --adapt-swaps 128`, 74% of drafts were accepted (2.47 tokens per round) and decode measured **67.6 tok/s**. The same flags without the adapt options measured 67.1 tok/s.
  - The Q8_0 sidecar drafter accepted more drafts (92% at `--spec 2`, 75% at `--spec 3`) but decoded slower, at 58.7 and 58.2 tok/s.
  - Width 4 accepted 57% of drafts and measured 54.4 tok/s.
  - With no drafter, `--spec 2` measured 48.2 tok/s under the same adaptive cache.
- Each answer was a sensible `is_prime` module. Its text differs between runs, and the cause is not MTP: Claude ran the same `--spec 1` command (no MTP, `--adapt-every 0 --pcie-frac 0`, `STRATA_KQ256=0`) three times, and the first token came out 71093, 71093 and then 2. The q4_lite path is not deterministic at near-tied logits. `STRATA_KQ256=1` (Q4_K downs through `kq256_rows`, opt-in) also changes the output at token 110 compared with `=0`.
- `--dump-logits` writes nothing on the q4_lite speculative path: the rows are written only in the canonical loop.
- Next is M4, the server config on port 8092, then decode at short context and at about 100K tokens.

## 2026-12-04 M4 — server (Claude)

- The q4_lite guard no longer refuses `--serve`. The serve loop runs the M1 verifier, the M2 prefill and the M3 drafter unchanged. The run config is `strata-qwen4-35b-ud-q3_k_xl.json`, which is local only and git-ignored because it holds the API key. `docs/QWEN4_35B.md` shows it without the key.
- Measured on the RTX 4060 Laptop on port 8092 through `/v1/chat/completions` (temperature 1.0, top_p 0.95, 512 max tokens, reasoning off), with the engine's own `strata serve: prompt ...` lines:
  - At `--max-context 32768` with FP16 KV (1,275 VRAM expert slots), short prompts decoded at 56–64 tok/s.
  - At `--max-context 131072` with `--kv int8` (718 slots), short prompts decoded at 52.7 and 54.8 tok/s.
  - On a 97,451-token prompt (PolyStrata source files plus the question), prompt reading took 100.6 s (969 tok/s). Decode measured 57.9 tok/s and drafts were accepted 64% of the time. A repeat request reused 97,446 tokens, read the rest in 78 ms and decoded at 57.4 tok/s.
- FP16 KV at 131,072 tokens stops with `no VRAM is left for the expert cache` (0 slots).
- Left: decode is about 55–65 tok/s, still short of the 70 tok/s goal. The first-token nondeterminism from M3 remains.

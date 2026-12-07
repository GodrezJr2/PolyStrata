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

## 2026-12-07 Performance pass (Claude) — 70 tok/s reached through the server

Three changes, each its own commit (`1d665291`, `618bde4b`, `45513b4f`):

- **One device allocation per shard for the native projections** (`STRATA_DENSE_POOL`, on in q4_lite). `cudaMalloc` backs each buffer with 2 MiB granules, so the 250 matrices (1,424 MiB of payload) had taken 1,700 MiB.
- **Batched 256 x 8 router in the verify window.** Qwen4 had used the per-token router path, which takes three launches per token per layer. It now takes the batched projection and `native_router_topk<256, 8>`. `STRATA_ROUTE_PER_TOKEN=1` restores the per-token path.
- **Hyper-connection projections read as the GGUF's Q8_0** (`STRATA_HC_Q8`, on in q4_lite). This was compiled out for `n_embd != 2560`. The Q8_0 copy (340 MiB) replaces the 640 MiB BF16 copy in the pack. The HC stages drop from about 3.6 to 2.1 ms per verify window.

Measured on the RTX 4060 Laptop (8 GB, display on the same GPU, about 870 MiB taken by desktop apps), 32 GB single-channel DDR5, UD-Q3_K_XL, 12 pool workers, in-file MTP drafter.

The CLI test used a 512-token coding answer at 8K context with `--spec 3 --prefill 128 --adapt-every 8 --adapt-swaps 128 --spec-min-p 0.35 --mtp-hnorm stream`. Each configuration ran 3 times, interleaved with the others:

| build | tok/s | ms per round | VRAM expert slots |
|---|---|---|---|
| before | 65.8–66.4 | 33.9 | 1,648–1,760 |
| pooled + batched router | 67.4–71.1 | 32.5 | 1,945 |
| + HC Q8_0 | 73.7–74.0 | 31.0 | 2,128 |

The server test used port 8092 with the usual config (`--max-context 131072 --kv int8`, `--spec 3`, MTP), through `/v1/chat/completions` at temperature 0 with 512 max tokens. Decode speeds are the engine's own `strata serve` lines:

- **Expert slots:** 777 before, 1,021 now.
- **Short coding prompts:** 5 different prompts, 2 passes. Decode was 70.3–77.5 tok/s (median 76.0), with a cache hit rate of 58–66%. On 4 Dec it was 53–58 tok/s.
- **32,879-token prompt (repo source):** prefill ran at 1,403 tok/s. Decode was 76.9 tok/s, and the follow-up decoded at 68.8 tok/s.
- **104,249-token prompt:** prefill ran at 1,352 tok/s. Decode was 65.6 tok/s, and the follow-up decoded at 65.1 tok/s. On 4 Dec, a similar 97K-token prompt gave 969 tok/s prefill and 57.9 tok/s decode.

The answers are coherent and stay on task. Their text differs from the BF16 read, as with any numeric change. The q4_lite path still gives different text from run to run at near ties.

**Power mode matters as much as the engine.** The server session on the morning of 7 Dec probed PCIe at 6.5 GB/s (normal is 12.5). The CPU pool reached 11.7 GB/s of expert bytes (normal is 24.6), and decode at 17–45K context was 28–35 tok/s. That looks like a low-power state (battery or a quiet mode), not an engine problem. The `strata generate: PCIe probe` line at start-up shows it.

## 2026-12-07 afternoon — elastic K/V on the server (Claude)

All numbers come from the server (port 8092, `--max-context 131072 --kv int8`, `--spec 3`, MTP, `STRATA_ARENA_PIN_GIB=8`) on the same RTX 4060 Laptop. They are the engine's own `strata serve` lines, with ms per verify round = decode ms / (generated - accepted). Use the server for A/Bs, not the CLI. Serve turns on route tail skip 7 and PcieAuto, which refines pcie_frac to 0.15–0.20, and the CLI keeps the probe's 0.35 with no tail skip. A CLI-only win (pin 16 + `--pcie-frac 0.20`: 29.3 vs 32.3 ms/round at 8K) did not carry over to the server.

**`--kv-grow` is now in the daily config.** The K/V gets physical VRAM only for the cells the requests reach. The rest goes to the expert cache.

| 512-token coding answers | expert slots | cache hits | ms per round | median tok/s |
|---|---|---|---|---|
| without `--kv-grow` (n=30) | 1,058 | 58–68% | 27.29 | ~75 |
| `--kv-grow` (n=10) | 1,963 | 69–78% | 25.04 | ~83 |

At first `--kv-grow` collapsed at long context. A 116K-token prompt read at 884 tok/s and decoded at 30.7 tok/s. With the bigger cache, `--prefill auto` picked a 7,680-token chunk whose loan took 1,536 of 1,845 slots. The K/V only grows into the slots below the loan, so it took the missing 0.9 GiB as new VRAM, and WDDM paged it (0 MiB free). Commit `7e562e70` makes CUDA0's loan leave room for the whole `--max-context` K/V: 824 slots, against a loan of 995 slots and a 4,608-token chunk. Without `--kv-grow` the loan rule is unchanged.

| 116,214-token prompt | prefill | decode | follow-up decode |
|---|---|---|---|
| without `--kv-grow` | 1,435 tok/s | 60.7 tok/s | 65.8 tok/s |
| `--kv-grow`, before `7e562e70` | 884 tok/s | 30.7 tok/s | — |
| `--kv-grow`, after | 1,464 tok/s | 65.1 tok/s | 67.1 tok/s |

In a mixed run (3 short, the long prompt and its follow-up, then 5 short), the K/V took 762 cache slots for the long prompt and gave them back. The cache refilled from the profile, and the following short answers ran at 80–86 tok/s.

Tried with no gain through the server (do not retry on this machine):
- `STRATA_L3_PREFETCH=1` (`b7a292dd`, opt-in): parked pool workers read the next layer's predicted CPU experts. The pool got ~0.3 ms faster, but the wait for the PCIe rings grew by as much, because the staging DMA reads the same single DDR5 channel.
- `STRATA_FS_SLOTS=8`: most look-ahead copies hit "no free slot" or "over budget". One run fell to 21–34 tok/s.
- `STRATA_ARENA_PIN_GIB=16` instead of 8: 26.82 vs 27.00 ms/round, within noise. Pin 8 stays.

## 2026-12-07 evening — server tuning on top of `--kv-grow` (Claude)

Same rig and method as the afternoon section. Every candidate ran two start-ups of 5 coding prompts × 512 tokens, interleaved with the baseline. Between start-ups of the same config, the median ms per round moves by up to 1.5 ms (22.8–24.2), so smaller differences are noise.

Adopted in the daily config:
- **`--adapt-async 1`.** With the arena, the adaptive tier's copy-in runs between verify windows on a helper thread instead of a window waiting for the round. 23.87 / 22.83 ms per round against 24.81 / 24.88. It is not bit-exact run to run.
- **A coding expert profile** (`77af4f29`: bench/profile_corpus_coding.json, tools/send_profile_prompts.py, recipe in docs/QWEN4_35B.md). It helps the first request after start-up most: hits 80.1% / 73.8% instead of 68.8%, 89.2 / 83.5 tok/s instead of 77.4.

With both, a mixed run (3 short, a 116K-token prompt and its follow-up, 5 short) gave 77–89 tok/s short, then 1,466 tok/s prefill and 68.0 tok/s decode on the long prompt (65.1 before), 67.3 on the follow-up, and 88–94 tok/s on the short ones after it. The K/V gave its 764 slots back, and they were refilled from the profile.

Tried, no gain:
- `--spec 4`: 79.2 vs 80.2 tok/s median. The same drafts are accepted (~262 per 512 tokens), and more are rejected.
- `STRATA_ADAPT_OVERLAP=1`: 25.12 vs 24.84 ms per round.
- `--adapt-swaps 64` / `32`, `--adapt-every 4 --adapt-swaps 64`, `--adapt-min-gain 3`: all inside the noise band (22.6–24.4 ms per round). The tier does use its whole budget, about 126 of 128 swaps per round.
- The S26 kernel switches on CUDA, CLI at 8K, 3 interleaved runs each:

  | switch | ms per round | text against the baseline |
  |---|---|---|
  | baseline | 30.72, 30.97 (and 32.28) | — |
  | `STRATA_LFUSE=1` | 30.65–30.93 | identical |
  | `STRATA_TSUM=1` | 30.50–30.59 | identical |
  | `STRATA_QFUSE=1` | 30.43–30.55 | different (not bit-exact on CUDA) |
  | all three | 30.27–30.37 | different |

  At most 1.5%, so none was turned on. `STRATA_FUSE_WAIT=1` was neutral on the server (25.16 vs 25.34).
- `--pool-workers 10` and `16` against 12: 23.27–24.44 and 22.64–23.40 ms per round against 23.00–23.72, the same.
- `--spec-min-p 0.25` and `0.45` against 0.35: 83.5 / 89.3 and 82.3 / 85.4 tok/s median against 88.4 / 92.5. The minimum draft probability changes how many drafts a round carries, so tok/s is the measure here; both are no faster.

## 2026-12-07 night — what the routing shortcuts cost in quality (Claude)

Serve skips missed tail experts by default (`STRATA_ROUTE_TAIL_SKIP=7`), and tail skip 6 measured −11% ms per round on the server. Both change the answers, so they were checked with a teacher-forced KL test:
1. The CLI wrote a reference answer with tail skip 0 (256 tokens, 8K context, coding profile) for 6 prompts: two coding, one math, one chat, one Indonesian and one story.
2. Each setting was forced along that same text (`--spec-follow`), and `STRATA_DUMP_COMMITTED_LOGITS` saved every committed row (FP32, 248,320 logits).
3. KL(reference ‖ setting) was averaged over all 1,540 rows. Top-1 is how often the two argmaxes agree.

A second skip-0 run gives KL 0.004 (top-1 99.2%). This floor comes from the story prompt alone (0.025); on the other prompts the second run gives KL 0. The CLI tok/s column is decode speed on the same forced text. It comes from single CLI runs, which vary by ±5% with CPU heat on this laptop.

| setting | KL | top-1 | CLI tok/s |
|---|---|---|---|
| tail skip 0 | — | — | 67.6–68.4 |
| skip 0, second run | 0.004 | 99.2% | — |
| tail skip 7 (serve default) | 0.022 | 96.2% | 71.5–72.9 |
| tail skip 6 | 0.036–0.038 | 95.1–95.3% | 76.6–76.8 |
| skip 7 + `STRATA_ROUTE_PRIOR=0.15` | 0.052 | 94.1% | 76.9 |
| skip 7 + prior 0.25 | 0.077 | 91.7% | 79.3 |
| skip 6 + prior 0.2 | 0.079 | 92.2% | 82.1 |
| skip 7 + prior 0.35 | 0.095 | 92.9% | 83.5 |
| skip 7 + prior 0.5 | 0.124 | 90.9% | 86.7 |
| skip 7 + prior 1 | 0.332 | 84.7% | 90.2 |

- Code and math move least. With prior 0.5, code2 has KL 0.019 and math 0.011, but the story prompt has 0.30.
- Tail skip 7 on Qwen4 moves the answers 4–8× more than the 0.003–0.006 measured on Qwen3-Next (docs/DETAILS.md). Here rank 7 is the last of 8 picks.
- Prior 0.5 moves the answers about as much as going from IQ3 to Q2 experts on Qwen3-Next (DETAILS.md: KL 0.10, top-1 90.6%).
- Per unit of KL, tail skip 6 beats the prior: it matches prior 0.15 in speed at a lower KL.

**`STRATA_ROUTE_PRIOR` for Qwen4** (`2a082ba9`). The kernel now also takes the 256 × 8 router. On the server (two start-ups of 5 coding prompts each), decode hits rose from ~77% to 92–94%:

| setting | ms per round | median tok/s |
|---|---|---|
| without the prior | 22.78 / 22.46 | 90.4 / 89.4 |
| prior 0.5 | 19.90 / 20.21 | 99.7 / 106.0 |
| prior 1 | 19.64 / 19.47 | 106.9 / 108.1 |

It stays opt-in. It is a "fast mode" for coding work where the KL above is acceptable, not part of the daily config.

Tried, no gain:
- **A weight threshold instead of a rank** (`STRATA_ROUTE_SKIP_WEIGHT=F`, not committed). A missed expert that every token of the window weighs below F was dropped, and its pick went to a resident expert of the same token. Against rank skip at the same KL it was no better: F = 0.05 gave KL 0.012 at 68.4 tok/s, 0.08 gave 0.023 at 72.1 (skip 7: 0.022 at 71.5), 0.10 gave 0.052 at 77.2 (skip 6: 0.038 at 76.8), and 0.12 gave 0.101 at 83.5 (the same as prior 0.35).
- **More VRAM expert slots.** In the CLI, 1,841 / 2,061 / 2,181 slots gave 5.11 / 4.72 / 4.52 CPU experts per layer, but ms per round (31.1 and 36.8 / 29.3 and 29.3 / 31.4 and 34.8) was swamped by CPU heat (the package touched 100 °C during the runs). Freeing the MTP draft layer's 432 MiB of experts (about 290 slots) would cut CPU experts by about 10%. That is worth at most ~4% per round, and less once draft acceptance drops, so it was not built.

- **The pool's layout and task count** (CLI, two interleaved passes; the text and the 4.58 CPU experts per layer were the same in every run):

  | pool | pass 1 ms per round | pass 2 ms per round | pass 2 pool GB/s |
  |---|---|---|---|
  | 12 workers (7 P + 5 E), 3 tasks per thread (default) | 32.19 | 28.81 | 33.3 |
  | `--pool-affinity p-cores --pool-workers 15` (P-cores and their SMT siblings) | 30.16 | 30.02 | 33.8 |
  | `--pool-workers 22` | 32.76 | 28.44 | 35.6 |
  | `--pool-tasks 96` | 32.66 | 28.46 | 35.8 |
  | `--pool-tasks 24` | 28.60 | 28.52 | 34.4 |

  Pass 1 ran while the CPU was hot, and pass 2 is the one to compare. P-cores only is ~1.5 ms slower. The others match the default.
- **`STRATA_POOL_UMWAIT=200000`** (parked pool workers sleep in UMWAIT C0.1 instead of spinning, to keep the CPU cooler). On the server it gave 23.15 / 24.12 ms per round against 23.12 / 22.82 without it, so no gain.

**Where the CPU time goes.** RAM is one 32 GB DDR5-5600 SO-DIMM in channel A, and the second slot is empty. A plain AVX2 read test reads 40–42 GB/s with 4–8 threads, 39.0 with 12 and 32.6 with 24. The pool's expert rows run at 33–36 GB/s when the CPU is cool and at 24–27 GB/s when it is hot. On this laptop, RAM bandwidth and CPU heat set the CPU side, not the pool's settings. A second matching SO-DIMM (dual channel) would roughly double the bandwidth the pool reads from. How much of that reaches decode speed was not measured, because the pool's wait is only part of a round.

# Qwen4-35B-A3B port

Current goal is at least 70 tok/s on a 512-token Qwen4-35B-A3B UD-Q3_K_XL coding answer on this Windows laptop, then through the OpenAI-compatible server. See `.codex-brief-3.md` for the milestones and `PROGRESS.md` for current results. The notes below record the initial opt-in port and its baseline.

## Status (2026-12-07, night)

The 70 tok/s goal is met through the server at 128K context. The daily config has `--kv-grow`, `--adapt-async 1` and the coding expert profile (`profile-coding.bin`). Short coding answers decode at ~85–93 tok/s median. A 116K-token prompt reads at 1,466 tok/s and decodes at 68 tok/s. See PROGRESS.md, 2026-12-07 afternoon, evening and night.

A server window takes about 23 ms. About 18 ms of it is GPU compute, and the rest is waiting for the CPU pool and the PCIe experts. RAM is a single 32 GB DDR5-5600 SO-DIMM. It reads 40–42 GB/s in a plain test, and the pool's rows reach 33–36 GB/s when the CPU is cool and 24–27 GB/s when it is hot. The pool's layout and task count made no difference. The second SO-DIMM slot is empty: dual channel is the largest remaining lever, and it is hardware, so it is Jay's call.

Decided:
- Run A/Bs through the server (`sab.py` in the session scratchpad), not the CLI. Serve adds route tail skip and PcieAuto, so CLI wins do not carry over. CLI runs also swing 10–20% with CPU heat (the package touches 100 °C). Same-config server start-ups differ by up to 1.5 ms per round, so take two start-ups per candidate, interleaved.
- Keep `STRATA_ARENA_PIN_GIB=8` (16 was neutral), `--spec 3` (4 was neutral), `--adapt-swaps 128` (64, 32, every 4 and min-gain 3 were all inside the noise), 12 pool workers and `--spec-min-p 0.35`.
- Leave the S26 fusion switches off on CUDA. They give at most 1.5%, and `STRATA_QFUSE` is not bit-exact.
- The daily config keeps the serve default tail skip 7 (teacher-forced KL 0.022). Tail skip 6 (KL 0.036, about −11% per round) and `STRATA_ROUTE_PRIOR=0.5` (KL 0.124, 100–106 tok/s) are documented as opt-in in docs/QWEN4_35B.md. Turning either on is Jay's choice.

Tried with no gain (do not retry here): L3 prefetch of next-layer CPU experts, `STRATA_FS_SLOTS`, pin 16, `--spec 4`, `STRATA_ADAPT_OVERLAP=1`, swap budget changes, `STRATA_FUSE_WAIT`, pool workers 10/16/22, `--pool-affinity p-cores`, `--pool-tasks 24/96`, `STRATA_POOL_UMWAIT`, a weight threshold for skipping (`STRATA_ROUTE_SKIP_WEIGHT`, not committed), and shrinking the MTP experts to free cache slots (at most ~4%, not built).

Next ideas:
- Jay's real workload is DeepSeek Harness. It sends a ~17K-token system prompt, and a short (~163-token) side request (probably the title) clobbers the cached prefix at each new session. On 7 Dec 2026 its turns decoded at 61-70 tok/s (6 Dec: 44-55), with 26-30 ms per round, 1.6-1.96 tokens per round, and a 12.8 s first-turn prompt read. Windows commit was 39.5 of 40.7 GiB, so the engine turned off the CPU prefill share and conversation parking would be skipped. A 16 GB page file was added on D: (7 Dec, active after a reboot). Next: test `--conversation-cache-mib 2048 --conversation-cache-min-tokens 4096` (a new session borrows the system prompt) and check that the CPU prefill share arms, then A/B on a Harness-like prompt.
- `--kv k8v4` at long context.
- Large pages for the expert arena (needs "Lock pages in memory" and a new logon, `tools/windows/enable_large_pages.ps1` as admin). Not measured on this laptop.

## Next performance tests (2026-12-06)

Use the RTX 4060 Laptop (8 GB VRAM, 32 GB single-channel DDR5), UD-Q3_K_XL, and the local API on port 8092. Keep the 131,072-token capacity. The December 4 server log for the current settings shows 57.0–67.5 tok/s across six short-prompt requests with 512 output tokens. One fresh 99,957-token prompt took 86.2 s to read and decoded at 52.1 tok/s. See `build-qwen4/serve-qwen4.log`. The experiments below are pending.

- [ ] **Measure the current config first.** Use the same coding prompts, sampling settings and output budget for each candidate. Alternate baseline and candidate, with five runs each. Report median decode tok/s, actual output tokens, time to first token and total request time separately for short input, a fresh ~100K repo prompt and a follow-up that reuses it. Record reused tokens and check the generated patch with its tests.
- [x] **Build a coding expert profile.** Done 7 Dec (`77af4f29`): first-request hits 69% → 74–80%. All 10,240 entries in the installed profile follow the uniform layer-interleaved order. The current server logged roughly 49–55% decode cache hits on the 512-token runs. Collect `--dump-routing` traces from representative coding tasks, check they contain records, then use `tools/make_profile.py` with `--no-base --n-layer 40 --n-expert 256` and a separate output file. Compare on different tasks after startup and again after the adaptive cache has warmed.
- [x] **Try `--kv-grow` with INT8 KV.** Done 7 Dec: a win once the prompt loan was capped (`7e562e70`). Verify in the startup log that growth is active. Compare expert slots and decode speed at short context, then fill ~100K and measure again. This tests whether unused context capacity can hold more experts early in a session.
- [ ] **Try `--kv k8v4` at long context.** Test it independently of KV growth. The format uses 816 bytes per cell against 1,056 for INT8. Record actual VRAM, expert slots, and speed. Use a task whose patch depends on a definition near the start of the repo prompt to check long-context quality.
- [ ] **Tune adaptive swaps and drafting separately.** 7 Dec: `--adapt-async 1` won; 64/32 swaps, every 4, min-gain 3 were noise. Compare the current swap schedule (`--adapt-every 8 --adapt-swaps 128`) with `--adapt-every 1 --adapt-swaps 40 --adapt-decay 0.96`. Record cache hits and decode speed. Then compare `--mtp-hnorm pooled` and `stream` with the same prefill chunk size, `--spec 3` and `--spec-min-p 0.35`. Earlier runs used different automatic chunk sizes.
- [ ] **Check prefix reuse in the actual coding client.** Replay a repo question, a tool result and a follow-up edit. Compare the reused-token count and time to first token with the raw API. In one local API run the second request reused 99,934 tokens and took 78 ms to read the remaining five. If the client loses that prefix, inspect the rendered messages to find the first change.

Keep candidate settings in a separate run config. Record results in `PROGRESS.md`, including patch-test failures. Select the daily config using time to a correct patch and report whether median decode reaches 70 tok/s.

## Initial port

- Read the trunk shape from GGUF. The released header declares 41 blocks, of which 40 run in the trunk and one belongs to MTP. Validate recurrent layers and compression ratios against the trunk.
- The trunk has 2048 hidden channels, 16 query heads, 2 KV heads, 256 experts with top-8 routing, 512-wide expert and shared FFNs, HC rank 256, and a 4096-wide recurrent value projection. PLE on layer 1 has 128-wide rows in a separate shard.
- The llama.cpp graph and Strata PR #7774 split `attn_qkv_gate`, `ssm_beta_alpha`, and `hc_*_down_inject` by output row. Reuse the existing engine operations, keep the source quantization, and enable the qwen4 tokenizer rule. The optional MTP tail has its own layout.
- Strata already had a separate q4_lite build before PR #7774. This worktree predates that shape support. Audit fixed CUDA sizes and dispatches before admitting the model to generation.
- Verify the header with a GPU-free test, build CUDA for sm_89, and run a short generation only after the existing download log has both shard SHA checks.

GitHub CLI configuration read failed with `Access is denied`. The public PR and diffs were available over HTTPS. This worktree's Git metadata is in `D:/PolyStrata/.git`; Git cannot create its index lock in this session.

## Build and checks

- The opt-in build uses the native verifier with one token per call for prompt and decode. Batched prefill, server mode, and MTP are outside this path.
- Windows x64, MSVC 19.44.35230, CUDA 13.0.88, sm_89. The q4_lite Release build and the Flash-Next Debug build linked and printed their versions. The RTX 4060 Laptop GPU has 8,188 MiB of VRAM and uses driver 621.47.
- The GPU-free test passed on the supplied metadata dump, the extracted first-shard header, and the committed fixture. It checks the trunk, the shape guard, and the fused tensor row offsets. The four existing GGUF tests passed on the default build. The 170 GPU machine-code sections in the six modified CUDA translation units match the default build from 3e164216 byte for byte.
- The Windows reader returned "refused: cannot open" for the in-progress shard while the downloader held the write handle. The header-only copy avoids that lock and contains no model weights.

## Q4_K expert downs and smoke test

- The two SHA-verified Unsloth UD-Q3_K_XL shards use IQ3_S or IQ4_XS gate/up and Q4_K down. The grouped CUDA down dispatch now takes Q4_K for `q4_lite`. Its prompt FP16 dequantizer already covered Q4_K. The q4_lite Release sm_89 build ran on the RTX 4060 Laptop GPU. The rebuilt Flash-Next CUDA object has the same 324 machine-code sections, byte for byte by symbol.
- The 55-token brief input encodes chat markers as ordinary text. All five runs gave the same correct `is_prime` function, then started another user turn. The packed template with special tokens enabled gives a 28-token prompt. The 384-token cap let the model finish at its EOS after 344 tokens. Both generated functions passed all integers from -20 through 10,000.
- On the 8,188 MiB RTX 4060 Laptop GPU, one timed 128-token run per setting gave the results below. Load is process start to `session is up`. Peak is total device VRAM sampled by `nvidia-smi -lms 100`. The first of 128 output tokens includes processing the last prompt token.

| Setting | Load | Peak VRAM | Prompt ms/token | Prompt tok/s | Decode ms/token | Decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--mmap-experts`, automatic workers | 7.86 s | 6,877 MiB | 103.97 | 9.62 | 68.01 | 14.70 |
| Resident RAM, automatic workers | 8.97 s | 6,870 MiB | 32.17 | 31.09 | 27.69 | 36.11 |
| Resident RAM, `--pool-workers 12` | 8.80 s | 6,870 MiB | 29.43 | 33.98 | 27.12 | 36.87 |

- The run with the 28-token prompt and EOS stopping used resident RAM and automatic workers. Load was 8.47 s and peak VRAM was 6,877 MiB. Prefill was 29.17 ms/token (34.28 tok/s) and decode was 27.35 ms/token (36.57 tok/s).
- `unknown argument: --threads`. The native CLI uses `--pool-workers`, with the host also taking work. The mmap run reported reading 194.5 MB per decode round. Resident RAM loaded 15.03 GiB, and the fastest run still took 27.12 ms per output token.
- Next: validate multi-token verifier state commits with forced proposals, then wire the separate Qwen4 MTP GGUF into the drafter and measure acceptance, memory and decode on 512-token answers. Enable single-GPU server mode and batched prefill after verifier and state parity. At 70 tok/s, the total draft and verify budget is 14.29 ms per emitted token.
- The linked worktree returned `fatal: Unable to create 'D:/PolyStrata/.git/worktrees/PolyStrata-qwen4/index.lock': Permission denied`. The smoke commit is in the local branch under `build-qwen4/task2-git`, based on `7974a001`. The exported bundle is `build-qwen4/qwen4-expert-down.bundle`. Run logs are `build-qwen4/task2-*.report`.

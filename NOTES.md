# Qwen4-35B-A3B port

Goal: Run the released two-shard Unsloth UD-Q3_K_XL model on the Windows CUDA Qwen engine. Enable its shape explicitly and keep Flash-Next as the default.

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

Next: after both shard SHA checks say OK, pack and run the short prompt in [docs/QWEN4_35B.md](docs/QWEN4_35B.md). Measure load time, peak VRAM, and decode tokens/s. The existing log had no completed SHA checks at the end of this session.

The local commit and its exported patch are under build-qwen4/. The original branch reference needs a session that can write the linked worktree's Git index.

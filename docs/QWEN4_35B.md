# Qwen4-35B-A3B on CUDA

Qwen4-35B-A3B uses the same GGUF architecture name as Flash-Next. Build a separate
`strata` with `-DSTRATA_GEOMETRY=q4_lite`. This build reads both original Unsloth shards.
The CUDA path runs on one GPU. Decode uses a single token per verifier call when no drafts are available.

From the x64 Visual Studio 2022 developer environment, with CUDA 13 and Ninja,
configure and build for your card. The example uses compute capability 8.9.
Point `STRATA_GGML_DIR` at the llama.cpp checkout used by setup when it is already on disk.

```powershell
cmake -S . -B build-q4-lite -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_ARCHITECTURES=89 -DSTRATA_BUILD_TESTS=OFF
cmake --build build-q4-lite --target strata --config Release
```

Keep both GGUF shards in the same directory. In PowerShell, set `$shard` to
the path of shard 1 and use the Python environment from setup. Prepend the CUDA
DLL directory to `PATH`. With setup's CUDA 13 Python packages, that directory is
`.venv\Lib\site-packages\nvidia\cu13\bin\x86_64` under the setup installation.

```powershell
python tools/iq_pack.py --gguf "$shard" --out pack/qwen4-35b --compat-bf16
python tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out pack/qwen4-35b/profile.bin
@'
import sys
from pathlib import Path

sys.path[:0] = ["tools", "serve"]
from frontend import ChatTemplate
from strata_tokenizer import Tokenizer

directory = Path("pack/qwen4-35b/tokenizer")
template = ChatTemplate(directory / "chat_template.jinja")
prompt = template.render([{"role": "user", "content": "Write is_prime in Python"}], enable_thinking=False)
tokens = Tokenizer.from_dir(directory).encode(prompt, parse_special=True)
Path("pack/qwen4-35b/tokens.txt").write_text(",".join(map(str, tokens)), encoding="ascii")
'@ | python -
.\build-q4-lite\strata.exe --native "$shard" --pack pack/qwen4-35b --tokens-file pack/qwen4-35b/tokens.txt --max-new 384 --max-context 1024 --expert-profile pack/qwen4-35b/profile.bin --expert-cache auto --stop-eos
```

Use `--mmap-experts` when available system RAM is too small for the resident
expert arena. The arena used 15.03 GiB of RAM on the tested UD-Q3_K_XL model.

The CLI prints generated token IDs. Decode them with
`Tokenizer.from_dir("pack/qwen4-35b/tokenizer").decode(ids)` to read the text.
The native pack keeps expert and attention weights in their original shards.
Q4_K expert downs use the existing prompt dequantizer and are enabled for the
512-wide FFN in the `q4_lite` CUDA build.
`--compat-bf16` builds the BF16 projections that the existing engine reads from
the pack. The engine locates the separate PLE table by tensor name and reads its
hash parameters from shard 1. Block 40 is the MTP tail. The CLI path uses the 40
trunk layers. Pass `--prefill 2048` to read prompts in batches before starting the
verifier. On the RTX 4060 Laptop with 8 GiB VRAM, 32 GB single-channel DDR5, the
UD-Q3_K_XL pack, resident RAM experts, and 12 pool workers, this processed a
2,052-token coding prompt at 927 tok/s and a 16,386-token coding prompt at
956 tok/s, including the time to refill the cache slots borrowed by prefill.
Server mode and MTP are outside this path.

For verifier parity, start with a greedy single-token run and save its output IDs.
Run the same prompt with `--spec 2`, `--spec 3`, or `--spec 4` and pass that ID file
to both `--spec-oracle` and `--spec-follow`. Add `--spec-corrupt N` to reject every
Nth proposal. Set `STRATA_DUMP_COMMITTED_LOGITS` to write a binary file of FP32 logit
rows starting at the last prompt position. Fix `--expert-cache` and use
`--adapt-every 0 --pcie-frac 0` for this comparison so an expert stays on the same
device. On the tested 32 GB Windows laptop, `STRATA_ARENA_PIN_GIB=8` let CUDA allocate
the cache while keeping the expert arena resident in RAM.

The geometry and fused row order follow [Strata PR #7774](https://github.com/Niko1221/Strata/pull/7774)
and [llama.cpp PR #33626](https://github.com/ggml-org/llama.cpp/pull/33626).

## Serving through the OpenAI-compatible server

Since phase 2 M4, the q4_lite build accepts `--serve`, so `serve/server.py --engine strata` can run Qwen4-35B-A3B.
This run config was used on the RTX 4060 Laptop (8 GB). Paths are examples; set your own `api_key`:

```json
{
 "exe": "D:/PolyStrata-qwen4/build-qwen4/cuda/strata.exe",
 "args": ["--native", "<shard 1>.gguf", "--pack", "<pack>", "--max-context", "131072",
          "--expert-profile", "<pack>/profile-coding.bin", "--expert-cache", "auto", "--pool-workers", "12",
          "--spec", "3", "--prefill", "auto", "--mtp", "<mtp runtime from tools/mtp_qwen4_rt.py>",
          "--mtp-draft-vocab", "data/draft_vocab_en.bin", "--mtp-q4", "head",
          "--adapt-every", "8", "--adapt-swaps", "128", "--adapt-async", "1", "--kv", "int8", "--kv-grow",
          "--mtp-hnorm", "stream", "--spec-min-p", "0.35"],
 "env": {"STRATA_ARENA_PIN_GIB": "8"},
 "tokenizer": "<pack>/tokenizer", "model_name": "qwen4-35b-a3b-ud-q3_k_xl",
 "lib_dirs": ["D:/PolyStrata/.venv/Lib/site-packages/nvidia/cu13/bin/x86_64"], "port": 8092, "api_key": "<key>"
}
```

At 131,072 tokens of context, FP16 KV leaves no VRAM for the expert cache, and the engine stops with
`no VRAM is left for the expert cache`. Use `--kv int8`.

`--kv-grow` gives the K/V physical VRAM only for the cells the requests reach, and lends the rest to the expert
cache. At 128K with `--kv int8` the cache holds 1,963 expert slots for short conversations instead of 1,058.
When a long prompt arrives, the K/V takes cache slots back, and a later short request returns them. On the RTX 4060
Laptop (7 Dec 2026, 512-token coding answers through the server), decode went from 27.3 to 25.0 ms per verify round
(about 75 to 83 tok/s median), with cache hits of 69–78% instead of 58–68%. A 116K-token prompt read at 1,464 tok/s
and decoded at 65 tok/s, against 1,435 and 61 tok/s without `--kv-grow`. This needs the engine from commit
`7e562e70` or later. Before it, `--prefill auto` lent the prompt path so many slots that a long prompt's K/V spilled
into new VRAM, and WDDM paged it (31 tok/s).

`--adapt-async 1` runs the adaptive tier's copies between verify windows instead of making a window wait for
them. With the arena it only copies experts in. On the RTX 4060 Laptop it cut a verify round from 24.8 to 23.4 ms
(two start-ups each). Like `--kv-grow`, it makes the text vary slightly from run to run.

### A coding expert profile

`--expert-cache auto` fills the expert cache in the order of `--expert-profile`. The adaptive tier then swaps in what
the conversation routes most. The pack's `profile.bin` ranks the pairs in a uniform order, so the first request after
start-up, and the first one after a long prompt has taken cache slots back, starts with a cold cache. A profile
ranked from coding traces fixes that for a coding workload:

1. Add `"--dump-routing", "<trace>.bin"` to the run config's `args`, start the server, and send it
   [bench/profile_corpus_coding.json](../bench/profile_corpus_coding.json) (12 coding prompts in Go, Rust,
   TypeScript, SQL, bash, C++, Python and Java):
   `python tools/send_profile_prompts.py bench/profile_corpus_coding.json --port 8092 --api-key <key>`
2. Stop the server, then run
   `python tools/make_profile.py <trace>.bin --no-base --n-layer 40 --n-expert 256 --out <pack>/profile-coding.bin`.
3. Remove `--dump-routing` and point `--expert-profile` at `profile-coding.bin` (the config above does).

On the RTX 4060 Laptop (7 Dec 2026, the config above with `--kv-grow`, 5 different 512-token coding prompts per
start-up, two start-ups each), the first request after start-up hit 80.1% and 73.8% of its experts in VRAM, decoding
at 89.2 and 83.5 tok/s. With `profile.bin` it hit 68.8% and decoded at 77.4 tok/s. The median over all 10 requests
went from 85.0 to 86.4 tok/s, because the adaptive tier catches up after a request or two. None of the 5 test
prompts is in the corpus.

### Faster decode for a small change in the answers (opt-in)

Serve skips a missed expert by default when every token of the verify window ranks it last of its 8
(`STRATA_ROUTE_TAIL_SKIP=7`). Two more settings in the run config's `env` trade answer fidelity for speed:

- `"STRATA_ROUTE_TAIL_SKIP": "6"` also skips the second-to-last rank.
- `"STRATA_ROUTE_PRIOR": "0.5"` gives the experts already in VRAM a logit bonus of 0.5 when the top 8 are picked.
  The weights stay the router's.

How far each one moves the answers was measured with teacher-forced KL against tail skip 0. Six prompts (two
coding, math, chat, Indonesian, a story), 1,540 forced tokens, RTX 4060 Laptop, 7 Dec 2026. CLI tok/s is from
single runs on the same forced text:

| env | KL | top-1 agreement | CLI tok/s |
|---|---|---|---|
| tail skip 0 | — | — | 67.6–68.4 |
| tail skip 7 (the serve default) | 0.022 | 96.2% | 71.5–72.9 |
| tail skip 6 | 0.036 | 95.3% | 76.6 |
| tail skip 7, prior 0.5 | 0.124 | 90.9% | 86.7 |

Through the server, with two start-ups of 5 coding prompts each, prior 0.5 decoded at 99.7 and 106.0 tok/s median.
Without it the same runs gave 90.4 and 89.4 tok/s. Code and math move least (prior 0.5: KL 0.011–0.019), and the
story prompt moves most (0.30). For comparison, Q2 experts instead of IQ3 on Qwen3-Next give KL 0.10
([DETAILS.md](DETAILS.md)). The full sweep is in PROGRESS.md, 2026-12-07 night.

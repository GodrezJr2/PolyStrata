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
          "--expert-profile", "<pack>/profile.bin", "--expert-cache", "auto", "--pool-workers", "12",
          "--spec", "3", "--prefill", "2048", "--mtp", "<mtp runtime from tools/mtp_qwen4_rt.py>",
          "--mtp-draft-vocab", "data/draft_vocab_en.bin", "--mtp-q4", "head",
          "--adapt-every", "8", "--adapt-swaps", "128", "--kv", "int8"],
 "env": {"STRATA_ARENA_PIN_GIB": "8"},
 "tokenizer": "<pack>/tokenizer", "model_name": "qwen4-35b-a3b-ud-q3_k_xl",
 "lib_dirs": ["D:/PolyStrata/.venv/Lib/site-packages/nvidia/cu13/bin/x86_64"], "port": 8092, "api_key": "<key>"
}
```

At 131,072 tokens of context, FP16 KV leaves no VRAM for the expert cache, and the engine stops with
`no VRAM is left for the expert cache`. Use `--kv int8`.

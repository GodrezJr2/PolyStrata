# Qwen4-35B-A3B on CUDA

Qwen4-35B-A3B uses the same GGUF architecture name as Flash-Next. Build a separate
`strata` with `-DSTRATA_GEOMETRY=q4_lite`. This build reads both original Unsloth shards.
The initial CUDA path runs one prompt or generation token at a time on one GPU.

From the x64 Visual Studio 2022 developer environment, with CUDA 13 and Ninja,
configure and build for your card. The example uses compute capability 8.9.
Point `STRATA_GGML_DIR` at the llama.cpp checkout used by setup when it is already on disk.

```powershell
cmake -S . -B build-q4-lite -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_ARCHITECTURES=89 -DSTRATA_BUILD_TESTS=OFF
cmake --build build-q4-lite --target strata --config Release
```

Keep both GGUF shards in the same directory. In PowerShell, set `$shard` to
the path of shard 1 and use the Python environment from setup.

```powershell
python tools/iq_pack.py --gguf "$shard" --out pack/qwen4-35b --compat-bf16
python tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out pack/qwen4-35b/profile.bin
$tokens = python -c "import sys; sys.path.insert(0, 'tools'); from strata_tokenizer import Tokenizer; t=Tokenizer.from_dir('pack/qwen4-35b/tokenizer'); print(','.join(map(str,t.encode('Write is_prime in Python'))))"
.\build-q4-lite\strata.exe generate --native "$shard" --pack pack/qwen4-35b --tokens "$tokens" --max-new 32 --max-context 512 --expert-profile pack/qwen4-35b/profile.bin --expert-cache auto --mmap-experts
```

The CLI prints generated token IDs. Decode them with
`Tokenizer.from_dir("pack/qwen4-35b/tokenizer").decode(ids)` to read the text.
The native pack keeps expert and attention weights in their original shards.
`--compat-bf16` builds the BF16 projections that the existing engine reads from
the pack. The engine locates the separate PLE table by tensor name and reads its
hash parameters from shard 1. Block 40 is the MTP tail. The CLI path uses the 40
trunk layers. Batched prefill, server mode, and the MTP draft are outside this path.

The geometry and fused row order follow [Strata PR #7774](https://github.com/Niko1221/Strata/pull/7774)
and [llama.cpp PR #33626](https://github.com/ggml-org/llama.cpp/pull/33626).

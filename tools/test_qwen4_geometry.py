"""Exercise the C++ GGUF reader against the released Qwen4-35B-A3B header without model weights."""
from __future__ import annotations

import argparse
import ast
from pathlib import Path
import subprocess
import tempfile

from gguf_reader import TensorInfo
from gguf_writer import GGUFWriter
from iq_pack import qwen4_trunk_views
from strata_tokenizer import Tokenizer


def read_header(path):
    meta = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition(" = ")
        if sep and key.startswith("qwen4exp."):
            meta[key] = ast.literal_eval(value)
        elif key == "general.architecture":
            meta[key] = value
    return meta


def check_pack_views(meta):
    types = [
        ("attn_qkv_gate", [2048, 12288], "attn_qkv", 8192, "attn_gate", 4096),
        ("ssm_beta_alpha", [2048, 64], "ssm_beta", 32, "ssm_alpha", 32),
        ("hc_attn_down_inject", [8192, 260], "hc_attn_down", 256, "hc_attn_inject", 4),
        ("hc_ffn_down_inject", [8192, 260], "hc_ffn_down", 256, "hc_ffn_inject", 4),
    ]
    path = Path("source.gguf")
    directory = {}
    for name, shape, *_ in types:
        key = f"blk.0.{name}.weight"
        directory[key] = None, TensorInfo(key, shape, 8, "Q8_0", 128), None, path
    tail = "blk.40.ffn_gate_exps.weight"
    directory[tail] = None, TensorInfo(tail, [2048, 512, 256], 21, "IQ3_S", 0), None, path
    views = qwen4_trunk_views(meta, directory)
    assert len(views) == 8 and tail not in views
    for _, (cols, _), first, first_rows, second, second_rows in types:
        stride = cols // 32 * 34
        for name, count, offset in ((first, first_rows, 128), (second, second_rows, 128 + first_rows * stride)):
            view = views[f"blk.0.{name}.weight"][1]
            assert (view.shape, view.offset, view.type_id) == ([cols, count], offset, 8), view


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", required=True, type=Path, help="built gguf_geometry_test executable")
    parser.add_argument("--header", type=Path, default=Path(__file__).with_name("fixtures") / "qwen4-35b-header.txt")
    args = parser.parse_args()
    meta = read_header(args.header)
    writer = GGUFWriter()
    for key, value in meta.items():
        kind = None
        if type(value) is int:
            kind = "u32"
        elif type(value) is float:
            kind = "f32"
        elif isinstance(value, list) and type(value[0]) is int:
            kind = "array:u64" if max(value) > 0xFFFFFFFF else "array:u32"
        writer.add(key, value, kind)
    with tempfile.TemporaryDirectory() as directory:
        fixture = writer.write(Path(directory) / "qwen4-header.gguf")
        subprocess.run([args.probe.resolve(), "--qwen4", fixture], check=True)
    check_pack_views(meta)
    assert Tokenizer(["a", "b", "ab"], [], pre="qwen4").encode("ab") == [2]
    assert Tokenizer(["a", "b", "ab"], [], pre="qwen35").encode("ab") == [0, 1]
    print("Qwen4 pack views and tokenizer passed")


if __name__ == "__main__":
    main()

"""Pack block 40 from the Qwen4-35B-A3B Q8_0 sidecar or UD-Q3_K_XL shard 1."""

import argparse
from pathlib import Path

import numpy as np

from _paths import add_gguf_py
from mtp_rt import q8_0

add_gguf_py()
import gguf


def pack(sidecar: Path, out: Path) -> None:
    source = gguf.GGUFReader(sidecar)
    tensors = {tensor.name: tensor for tensor in source.tensors}
    types = gguf.GGMLQuantizationType
    hidden, ff, experts, streams, rank = 2048, 512, 256, 4, 256
    hc = hidden * streams
    block = "blk.40."
    eh_tensor = tensors.get(block + "nextn.eh_proj.weight")
    if eh_tensor is None or eh_tensor.tensor_type not in (types.Q8_0, types.Q4_K):
        raise ValueError("blk.40.nextn.eh_proj.weight must be Q8_0 or Q4_K")
    quant = eh_tensor.tensor_type

    def get(name, shape, kind):
        tensor = tensors.get(block + name)
        if tensor is None or tuple(tensor.shape) != shape or tensor.tensor_type != kind:
            raise ValueError(f"{block}{name} must be {kind.name} with GGUF dimensions {shape}")
        return tensor

    dense = []

    def add(name, kind, rows, cols, data):
        dense.append((name + ".weight", kind, rows, cols, np.ascontiguousarray(data)))

    def weights(name, shape, kind):
        tensor = get(name + ".weight", shape, kind)
        return np.asarray(tensor.data)

    def to_bf16(data, kind):
        values = gguf.quants.dequantize(data, kind)
        return gguf.quants.quantize(values, types.BF16)

    def dense_q8(data):
        if quant == types.Q8_0:
            return data
        values = gguf.quants.dequantize(data, quant)
        return np.frombuffer(q8_0(values), dtype=np.uint8)

    eh = weights("nextn.eh_proj", (2 * hidden, hidden), quant)
    block_size, block_bytes = gguf.GGML_QUANT_SIZES[quant]
    row_bytes = hidden // block_size * block_bytes
    eh = eh.reshape(hidden, 2 * row_bytes)
    add("fc_embedding", "q8_0", hidden, hidden, dense_q8(eh[:, :row_bytes]))
    add("fc_hidden", "q8_0", hidden, hidden, dense_q8(eh[:, row_bytes:]))
    for src, dst, width in (
        ("nextn.enorm", "pre_fc_norm_embedding", hidden),
        ("nextn.hnorm", "pre_fc_norm_hidden", hc),
        ("nextn.hc_head_norm", "hyper_connection_mixer.hc_norm", hc),
        ("attn_q_norm", "self_attn.q_norm", 256),
        ("attn_k_norm", "self_attn.k_norm", 256),
    ):
        add(dst, "f32", 1, width, weights(src, (width,), types.F32))

    for half, name in (("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection")):
        prefix = f"hc_{half}_"
        fused = to_bf16(weights(prefix + "down_inject", (hc, rank + streams), quant), quant)
        add(name + ".input_mix_weight_down", "bf16", rank, hc, fused[:rank])
        add(name + ".block_inject_weight", "bf16", streams, hc, fused[rank:])
        add(name + ".input_mix_weight_up", "bf16", hc, rank,
            to_bf16(weights(prefix + "up", (rank, hc), quant), quant))
        add(name + ".hc_norm", "f32", 1, hc, weights(prefix + "norm", (hc,), types.F32))

    for src, dst, rows, cols in (
        ("nextn.hc_head_down", "hyper_connection_mixer.input_mix_weight_down", rank, hc),
        ("nextn.hc_head_up", "hyper_connection_mixer.input_mix_weight_up", hc, rank),
    ):
        add(dst, "bf16", rows, cols, to_bf16(weights(src, (cols, rows), quant), quant))

    for src, dst, rows, cols in (
        ("attn_q", "self_attn.q_proj", 8192, hidden),
        ("attn_k", "self_attn.k_proj", 512, hidden),
        ("attn_v", "self_attn.v_proj", 512, hidden),
        ("attn_output", "self_attn.o_proj", hidden, 4096),
        ("ffn_gate_shexp", "mlp.shared_expert.gate_proj", ff, hidden),
        ("ffn_up_shexp", "mlp.shared_expert.up_proj", ff, hidden),
        ("ffn_down_shexp", "mlp.shared_expert.down_proj", hidden, ff),
    ):
        add(dst, "q8_0", rows, cols, dense_q8(weights(src, (cols, rows), quant)))

    add("mlp.gate", "bf16", experts, hidden,
        to_bf16(weights("ffn_gate_inp", (hidden, experts), types.F32), types.F32))
    add("mlp.shared_expert_gate", "bf16", 1, hidden,
        to_bf16(weights("ffn_gate_inp_shexp", (hidden,), types.F32), types.F32))

    # The drafter shares the trunk's embedding and vocabulary head. Keep just the MTP layer in this runtime.
    gate = weights("ffn_gate_exps", (hidden, ff, experts), quant)
    up = weights("ffn_up_exps", (hidden, ff, experts), quant)
    down = weights("ffn_down_exps", (ff, hidden, experts), quant)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "experts.bin").open("wb") as file:
        for g, u, d in zip(gate, up, down):
            for part in (g, u, d):
                file.write(part.tobytes())

    index = []
    with (out / "dense.bin").open("wb") as file:
        for name, kind, rows, cols, data in dense:
            file.write(b"\0" * (-file.tell() % 256))
            index.append(f"{name} {kind} {rows} {cols} {file.tell()} {data.nbytes}")
            file.write(data.tobytes())
    (out / "dense.txt").write_text("\n".join(index) + "\n", encoding="ascii")
    (out / "experts.txt").write_text(quant.name + "\n", encoding="ascii")
    print(f"Packed {(out / 'experts.bin').stat().st_size} expert bytes and {len(index)} dense tensors in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        pack(args.gguf, args.out)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"mtp_qwen4_rt: {exc}\n")

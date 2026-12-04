#pragma once

#include "strata/artifact/gguf_reader.hpp"

#include <algorithm>
#include <charconv>
#include <iterator>
#include <stdexcept>
#include <string_view>

namespace strata::core {

// llama.cpp stores these pairs as adjacent output rows. Each view keeps the source type and byte offset.
inline std::vector<TensorInfo> qwen4_trunk_tensors(const GgufFile& file, const ModelGeometry& g) {
    struct Split {
        std::string_view fused, first, second;
        uint64_t columns, first_rows, second_rows;
    };
    const uint64_t n = (uint64_t) g.n_embd, hc = (uint64_t) g.hc, lr = (uint64_t) g.hc_lr;
    const Split splits[] = {
        {"attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight", n,
         (uint64_t) g.ssm_conv_channels, (uint64_t) g.ssm_value_dim},
        {"ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight", n,
         (uint64_t) g.ssm_v_heads, (uint64_t) g.ssm_v_heads},
        {"hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight", n * hc, lr, hc},
        {"hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight", n * hc, lr, hc},
    };
    std::vector<TensorInfo> result;
    for (const TensorInfo& t : file.tensors()) {
        if (t.name.starts_with("blk.")) {
            const size_t dot = t.name.find('.', 4);
            if (dot == std::string::npos)
                throw std::runtime_error("invalid layer tensor name: " + t.name);
            int64_t layer = -1;
            const auto parsed = std::from_chars(t.name.data() + 4, t.name.data() + dot, layer);
            if (parsed.ec != std::errc{} || parsed.ptr != t.name.data() + dot || layer < 0)
                throw std::runtime_error("invalid layer tensor name: " + t.name);
            if (layer >= g.n_layers) continue;
            const std::string_view suffix(t.name.data() + dot + 1, t.name.size() - dot - 1);
            const auto* split = std::find_if(std::begin(splits), std::end(splits),
                                             [&](const Split& s) { return s.fused == suffix; });
            if (split != std::end(splits)) {
                const uint64_t rows = split->first_rows + split->second_rows;
                const uint64_t bytes = tensor_payload_bytes(t);
                if (t.shape.size() != 2 || t.shape[0] != split->columns || t.shape[1] != rows || bytes == 0 ||
                    bytes % rows != 0 || t.offset > file.file_size() - file.data_start() ||
                    bytes > file.file_size() - file.data_start() - t.offset)
                    throw std::runtime_error("invalid fused projection: " + t.name);
                const std::string prefix = t.name.substr(0, dot + 1);
                const std::string first = prefix + std::string(split->first);
                const std::string second = prefix + std::string(split->second);
                if (file.find(first) || file.find(second))
                    throw std::runtime_error("both fused and split projections are present: " + t.name);
                result.push_back({first, {split->columns, split->first_rows}, t.type, t.offset});
                result.push_back({second, {split->columns, split->second_rows}, t.type,
                                  t.offset + bytes / rows * split->first_rows});
                continue;
            }
        }
        result.push_back(t);
    }
    return result;
}

}  // namespace strata::core

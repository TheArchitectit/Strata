#pragma once

#include <cstdint>
#include <string_view>

namespace strata::glimmer {

struct GlimmerTensorContract {
    std::string_view layer_prefix{"blk."};
    std::string_view dense_qkv_role{"attn_q.weight"};
    std::string_view ffn_gate_role{"ffn_gate.weight"};
    std::string_view ffn_up_role{"ffn_up.weight"};
    std::string_view ffn_down_role{"ffn_down.weight"};
    std::string_view tokenizer_kind{"gguf-bpe"};
    std::string_view container_format{"gguf"};

    constexpr bool valid() const noexcept {
        return !layer_prefix.empty() &&
               !dense_qkv_role.empty() &&
               !ffn_gate_role.empty() &&
               !ffn_up_role.empty() &&
               !ffn_down_role.empty() &&
               !tokenizer_kind.empty() &&
               !container_format.empty();
    }
};

struct GlimmerFamilyDescriptor {
    std::string_view arch_key{"muse-glimmer"};
    std::string_view arch_alias{"muse_glimmer"};
    std::string_view display_name{"Muse-Glimmer-1.5-30B"};
    int num_layers = 52;
    int swa_window = 2048;
    int default_max_context = 32768;
    int default_vocab_size = 202048;
    int kPatchTokenId = 200092;
    int kImageStartTokenId = 200080;
    int kImageEndTokenId = 200081;
    int default_image_size = 896;
    int default_patch_size = 14;
    int default_merge_size = 2;
    std::string_view default_drafter{"dflash2"};
    GlimmerTensorContract tensors{};

    constexpr bool valid() const noexcept {
        return !arch_key.empty() &&
               !arch_alias.empty() &&
               !display_name.empty() &&
               num_layers > 0 &&
               swa_window >= 0 &&
               default_max_context > 0 &&
               default_vocab_size > 0 &&
               kPatchTokenId >= 0 && kPatchTokenId < default_vocab_size &&
               kImageStartTokenId >= 0 && kImageStartTokenId < default_vocab_size &&
               kImageEndTokenId >= 0 && kImageEndTokenId < default_vocab_size &&
               default_image_size > 0 &&
               default_patch_size > 0 &&
               default_merge_size > 0 &&
               !default_drafter.empty() &&
               tensors.valid();
    }
};

inline constexpr GlimmerFamilyDescriptor kMuseGlimmerDescriptor{};

struct PlanCheck {
    bool ok = true;
    const char* reason = "";
    constexpr explicit operator bool() const noexcept { return ok; }
};

inline constexpr PlanCheck validate_swa_resume(int target_swa_ring_cap, int target_sw_win,
                                               std::int64_t target_swa_oldest, int pos0,
                                               int kv_valid_end, bool kv_corrupted) noexcept {
    if (pos0 <= 0) {
        return {true, ""};
    }
    if (kv_corrupted) {
        return {false, "KV cache invalidated by previous cancellation; start from pos0=0"};
    }
    if (pos0 > kv_valid_end) {
        return {false, "Explicit pos0 exceeds initialized KV extent"};
    }
    if (target_swa_ring_cap > 0 && target_swa_oldest > 0) {
        const std::int64_t earliest = (static_cast<std::int64_t>(pos0) + 1 - target_sw_win > 0)
            ? (static_cast<std::int64_t>(pos0) + 1 - target_sw_win)
            : 0;
        if (earliest < target_swa_oldest) {
            return {false, "Explicit pos0 needs SWA keys older than the live ring"};
        }
    }
    return {true, ""};
}

inline constexpr PlanCheck validate_batch_policy(int max_batch, int kv_mode /*0=fp16,1=q8,2=q5,3=q4*/,
                                                 bool elastic) noexcept {
    if (max_batch < 1) {
        return {false, "max_batch must be >= 1"};
    }
    if (max_batch > 1 && elastic) {
        return {false, "--batch > 1 is not supported with --elastic 1"};
    }
    if (max_batch > 1 && (kv_mode == 2 || kv_mode == 3)) {
        return {false, "--batch > 1 requires --kv fp16 or --kv q8_0"};
    }
    return {true, ""};
}

inline constexpr PlanCheck validate_hip_device(int warp_size) noexcept {
    if (warp_size == 32) {
        return {true, ""};
    }
    return {false, "HIP muse-glimmer kernels require wave32 (RDNA2/3/4); wave64 devices are not yet supported"};
}

inline bool parse_env_bool(const char* val, bool fallback) noexcept {
    if (val == nullptr || val[0] == '\0') {
        return fallback;
    }
    const std::string_view sv(val);
    if (sv == "0" || sv == "false" || sv == "FALSE" ||
        sv == "off" || sv == "OFF" || sv == "no" || sv == "NO") {
        return false;
    }
    if (sv == "1" || sv == "true" || sv == "TRUE" ||
        sv == "on" || sv == "ON" || sv == "yes" || sv == "YES") {
        return true;
    }
    return fallback;
}

inline bool penalty_counts_prompt(const char* env_val) noexcept {
    // Matches glimmer_engine.cu and hip/glimmer_hip.cu: default is false unless explicitly enabled.
    return parse_env_bool(env_val, false);
}

struct GlimmerRuntimeFlags {
    bool penalty_prompt = false;
    bool bf16_prefill = false;
    bool fuse_q8_epi = true;

    template <typename Lookup>
    static GlimmerRuntimeFlags from_lookup(Lookup&& lookup) {
        GlimmerRuntimeFlags flags;
        flags.penalty_prompt = penalty_counts_prompt(lookup("STRATA_PENALTY_PROMPT"));
        flags.bf16_prefill = parse_env_bool(lookup("GLIMMER_BF16_PREFILL"), false);
        flags.fuse_q8_epi = parse_env_bool(lookup("GLIMMER_FUSE_Q8_EPI"), true);
        return flags;
    }
};

} // namespace strata::glimmer

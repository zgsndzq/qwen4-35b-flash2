// include/strata/core/gen_expert_policy.hpp - Feature STRATA_EXP_GEN_CACHE.
// Generational ("Redis-like") expert working set for the adaptive VRAM tier.
//
// The tier's existing rule decays every expert's routing count by a single factor
// each round (--adapt-decay, 0.92 on our mid-coverage config) and swaps in the
// highest-scoring missing experts.  That mixes two very different timescales:
//   * young generation - experts routed in the current request/window (local
//     routing consistency: ~51% of the next 16-token window repeats the previous
//     one), which need to enter VRAM quickly;
//   * old generation - experts that have been useful repeatedly over the session
//     ("used -> remembered"), which must not be evicted by a transient burst.
//
// This policy keeps an old-generation score per (layer, expert) with slow decay
// and a periodic major GC that clears cold old entries.  It transforms the raw
// per-round routing counts into the score handed to adapt(); the swap rules,
// residency table and copy machinery are untouched, so with the flag off the
// engine is byte-for-byte identical to upstream.
#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace strata::core {

inline bool gen_expert_cache_enabled(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

struct GenExpertCfg {
    float old_decay = 0.98f;   // old generation per-round decay (slow forget)
    float old_weight = 0.60f;  // old generation's share of the score
    float young_weight = 1.0f; // current round's routing share
    float old_cap = 8.0f;      // cap on accumulated old score
    float gc_floor = 0.25f;    // major GC clears old entries below this
    int gc_every = 32;         // major GC cadence in adapt rounds (0 = off)
};

class GenExpertPolicy {
public:
    explicit GenExpertPolicy(size_t n, GenExpertCfg cfg = {}) : old_(n, 0.0f), cfg_(cfg) {}

    /// `usage` in: raw routing counts since the last round; out: generational score for adapt().
    void score_round(std::vector<float>& usage, int round) {
        const bool major_gc = cfg_.gc_every > 0 && round > 0 && (round % cfg_.gc_every == 0);
        for (size_t i = 0; i < usage.size() && i < old_.size(); ++i) {
            float old = old_[i] * cfg_.old_decay;
            if (major_gc && old < cfg_.gc_floor) old = 0.0f;
            const float young = usage[i];
            if (young > 0.0f)
                old = std::min(cfg_.old_cap, old + std::min(young, 3.0f));
            old_[i] = old;
            usage[i] = cfg_.young_weight * young + cfg_.old_weight * old;
        }
    }

private:
    std::vector<float> old_;
    GenExpertCfg cfg_;
};

}  // namespace strata::core

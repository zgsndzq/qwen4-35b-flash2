// include/strata/core/moe_cal.hpp - MoE routing weight quality-ratio calibration: gate + host reference.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// When the router computes only a SUBSET S of each token's experts (r < n_expert under tail-skip, or a runtime
// STRATA_MOE_K override), the renormalised weights from `router_top10.cu` preserve the router sum but not the
// TRAINED quality ratio: at training time every token was softmaxed and renormalised over all n_expert, while
// the served weights live in the renormalised sub-universe S.  STRATA_MOE_CAL=token_alpha rescales each token's
// served weights by the quality ratio alpha_t = mass_S / mass_train, where p = softmax(logits) over the FULL
// expert set, mass_S = sum_{i in S} p_i and mass_train = sum of the top k_train probabilities (the trained
// expert count, k_train == n_expert_used, e.g. 8 for q4_lite's 256 experts).  This header is header-only and
// pure host: the gate readers match `device_hits_plan.hpp`'s env style, and `token_alpha_calibrate` is the
// reference implementation unit tests and device kernels are checked against (double accumulation, same
// expressions as the CUDA kernel's softmax: exp((double)l - (double)mx), one ascending serial sum).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "tail_skip_default.hpp"  // tail_skip_rank_from_text: one env reader, one rule

namespace strata::core {

/// Lower clamp on mass_train, so a near-zero training mass cannot blow alpha up to infinity.
inline constexpr float kMoeCalClampEps = 1e-8f;

/// STRATA_MOE_CAL: default off.  "token_alpha" (the only implemented scheme) and "1" both mean on; anything else
/// (0, empty, an unknown scheme name) is off, as the tail-skip rule treats unrecognised text.
inline bool moe_cal_enabled() {
    const char* text = std::getenv("STRATA_MOE_CAL");
    if (text == nullptr) return false;
    return std::strcmp(text, "token_alpha") == 0 || std::strcmp(text, "1") == 0;
}

/// STRATA_MOE_K: runtime expert count override.  Not set, empty, or <= 0 -> -1 (no override).
inline int moe_k_override() {
    const char* text = std::getenv("STRATA_MOE_K");
    if (text == nullptr) return -1;
    const int r = std::atoi(text);
    return r > 0 ? r : -1;
}

/// Whether STRATA_ROUTE_TAIL_SKIP is actually skipping (rank > 0).  Same env text rule as tail_skip_default.hpp.
inline bool moe_tail_skipping() {
    return tail_skip_rank_from_text(std::getenv("STRATA_ROUTE_TAIL_SKIP")) > 0;
}

/// The composite gate.  Calibration is ACTIVE only when STRATA_MOE_CAL is on AND the served universe differs from
/// the trained one: the runtime k override makes r != k_train, or tail-skip is dropping low-rank experts (r <
/// k_train there, but an override of r == k_train with skipping still leaves missed experts uncomputed).  With
/// neither, weights are already the trained renormalisation and alpha would be ~1 - do nothing.
inline bool moe_cal_active(int k_train, int r) {
    return moe_cal_enabled() && (r != k_train || moe_tail_skipping());
}

/// Host reference: the sum of the top k_train softmax probabilities of ONE token's logits, in double.
/// Mirrors router_top10.cu's softmax exactly - exp((double) l[e] - (double) mx), one ascending serial sum - and
/// picks the top k_train by repeated argmax with the LOWEST index on a tie (the kernel's stable order), no sort.
/// k_train clamped into [0, n_expert].
inline double compute_mass_train(const float* logits, int n_expert, int k_train) {
    if (logits == nullptr || n_expert <= 0 || k_train <= 0) return 0.0;
    k_train = std::min(k_train, n_expert);

    float mx = std::numeric_limits<float>::lowest();
    for (int e = 0; e < n_expert; ++e) mx = std::fmax(mx, logits[e]);

    // exp in double, ascending-index serial sum - the kernel's expressions, host-side.
    std::vector<double> ex(static_cast<size_t>(n_expert));
    double total = 0.0;
    for (int e = 0; e < n_expert; ++e) {
        ex[static_cast<size_t>(e)] = std::exp((double) logits[e] - (double) mx);
        total += ex[static_cast<size_t>(e)];
    }
    if (!(total > 0.0)) return 0.0;

    // top k_train of the exps == top k_train of the probabilities (same positive denominator).
    double top = 0.0;
    for (int i = 0; i < k_train; ++i) {
        double bv = -std::numeric_limits<double>::infinity();
        size_t bi = static_cast<size_t>(n_expert);           // sentinel that loses to every real index
        for (size_t e = 0; e < static_cast<size_t>(n_expert); ++e) {
            if (ex[e] > bv) { bv = ex[e]; bi = e; }          // strict > keeps the LOWEST index on a tie
        }
        top += ex[bi];
        ex[bi] = -std::numeric_limits<double>::infinity();   // taken
    }
    return top / total;
}

/// Host reference of the token_alpha scheme, per token t:
///   p = softmax(logits[t]) over the FULL n_expert set;
///   mass_S     = sum_{i in S} p_i, where S = the k served experts ids[t*k .. t*k+k);
///   mass_train = sum of the top k_train p (see compute_mass_train);
///   weights[t*k + j] *= alpha_t with alpha_t = mass_S / max(mass_train, kMoeCalClampEps).
/// weights is n_tokens x k and updated IN PLACE (the renormalised router output).  Invalid ids are skipped in
/// mass_S (the kernel never emits them; the host reference is defensive).  Pure host C++ - no GPU headers - so a
/// unit test .cpp can include it directly and compare against the CUDA kernel bit-for-bit.
inline void token_alpha_calibrate(const float* logits, int n_tokens, int n_expert, float* weights,
                                  const int* ids, int k, int k_train) {
    if (logits == nullptr || weights == nullptr || ids == nullptr) return;
    if (n_tokens <= 0 || k <= 0 || n_expert <= 0 || k_train <= 0) return;

    std::vector<double> ex(static_cast<size_t>(n_expert));
    for (int t = 0; t < n_tokens; ++t) {
        const float* l = logits + static_cast<size_t>(t) * n_expert;
        float mx = std::numeric_limits<float>::lowest();
        for (int e = 0; e < n_expert; ++e) mx = std::fmax(mx, l[e]);
        double total = 0.0;
        for (int e = 0; e < n_expert; ++e) {
            ex[static_cast<size_t>(e)] = std::exp((double) l[e] - (double) mx);
            total += ex[static_cast<size_t>(e)];
        }
        if (!(total > 0.0)) continue;

        // mass_S: the served experts' probability mass (the ids are distinct in kernel output; a repeated id
        // here would double-count, matching a naive per-index sum - the defensive contract only).
        double mass_s = 0.0;
        for (int j = 0; j < k; ++j) {
            const int e = ids[static_cast<size_t>(t) * k + j];
            if (e < 0 || e >= n_expert) continue;
            mass_s += ex[static_cast<size_t>(e)];
        }

        // mass_train over the SAME ex[] (already in double): reuse the selection without recomputing exp.
        int kt = std::min(k_train, n_expert);
        double top = 0.0;
        for (int i = 0; i < kt; ++i) {
            double bv = -std::numeric_limits<double>::infinity();
            size_t bi = static_cast<size_t>(n_expert);
            for (size_t e = 0; e < static_cast<size_t>(n_expert); ++e) {
                if (ex[e] > bv) { bv = ex[e]; bi = e; }
            }
            top += ex[bi];
            ex[bi] = -std::numeric_limits<double>::infinity();
        }
        const double mass_train = top / total;
        mass_s /= total;   // normalize: alpha = (mass_s/total) / (top/total)

        const double alpha = mass_s / std::max(mass_train, (double) kMoeCalClampEps);
        for (int j = 0; j < k; ++j) {
            weights[static_cast<size_t>(t) * k + j] =
                (float) ((double) weights[static_cast<size_t>(t) * k + j] * alpha);
        }
    }
}

}  // namespace strata::core


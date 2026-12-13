// src/core/device_hits_plan_test.cpp - CPU unit tests for partial-VRAM device hit planning and tail-skip weight renormalization.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#include "strata/core/device_hits_plan.hpp"
#include "strata/core/moe_cal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <random>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static void env_set(const char* key, const char* val) {
#ifdef _WIN32
    const std::string assignment = std::string(key) + "=" + (val ? val : "");
    _putenv(assignment.c_str());
#else
    if (val != nullptr && *val != '\0') setenv(key, val, 1);
    else unsetenv(key);
#endif
}

int main() {
    using namespace strata::core;

    CHECK(!device_hits_env_on(nullptr));
    CHECK(!device_hits_env_on(""));
    CHECK(!device_hits_env_on("0"));
    CHECK(device_hits_env_on("1"));

    CHECK(!route_tail_renorm_env_on(nullptr));
    CHECK(!route_tail_renorm_env_on("0"));
    CHECK(route_tail_renorm_env_on("1"));

    constexpr int K = 10;
    constexpr int NE = 512;
    constexpr long long capx = 80;
    constexpr long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    constexpr size_t plan_words = (size_t) (ptr_off + 4 * capx + capx + 16);
    constexpr uintptr_t cache_base = 0x50000000u;
    constexpr long long blob = 4096;

    std::mt19937 rng(20261120u);
    std::vector<unsigned long long> slot_off(1024);
    for (size_t s = 0; s < slot_off.size(); ++s) slot_off[s] = (unsigned long long) s * 8192u + (s % 5u) * 64u;

    // Sweep residency fractions (0%, 35%, 80%, 100%) and entry counts 1..80.
    const int hit_pcts[4] = {0, 35, 80, 100};
    for (int pct : hit_pcts) {
        std::vector<int32_t> res(NE, -1);
        for (int e = 0; e < NE; ++e) {
            if ((int) (rng() % 100) < pct) res[(size_t) e] = (e * 13 + 7) % 900;
        }
        if (pct == 0) std::fill(res.begin(), res.end(), -1);
        if (pct == 100) {
            for (int e = 0; e < NE; ++e) res[(size_t) e] = e;
        }

        for (int n : {1, 10, 23, 60, 80}) {
            std::vector<int32_t> ids((size_t) n);
            for (int i = 0; i < n; ++i) ids[(size_t) i] = (int32_t) (rng() % 24) * 7;
            if (n >= 10) ids[n - 1] = -1;   // out-of-range sentinel safety

            for (int use_off = 0; use_off < 2; ++use_off) {
                std::vector<int32_t> plan(plan_words, -99);
                build_device_hits_plan(ids.data(), n, K, res.data(), NE, cache_base,
                                       use_off ? slot_off.data() : nullptr, blob, plan.data(), capx);

                const int groups = plan[0];
                const int entries = plan[1];
                CHECK(plan[2] == 0);
                CHECK(plan[4 + groups] == entries);
                CHECK(plan[(size_t) (ptr_off + 4 * capx)] == entries);
                if (pct == 0) CHECK(groups == 0 && entries == 0);

                // Every hit entry in [0, n) must appear exactly once in dst[0..entries), and no miss entry may appear.
                const int32_t* dst = plan.data() + 4 + capx + 1;
                const int32_t* tok = dst + capx;
                std::vector<int> seen_entry((size_t) n, 0);
                for (int p = 0; p < entries; ++p) {
                    const int d = dst[p];
                    CHECK(d >= 0 && d < n);
                    CHECK(tok[p] == d / K);
                    const int32_t e = ids[(size_t) d];
                    CHECK(e >= 0 && e < NE && res[(size_t) e] >= 0);
                    ++seen_entry[(size_t) d];
                }
                for (int i = 0; i < n; ++i) {
                    const int32_t e = ids[(size_t) i];
                    const bool is_hit = (e >= 0 && e < NE && res[(size_t) e] >= 0);
                    CHECK(seen_entry[(size_t) i] == (is_hit ? 1 : 0));
                }
            }
        }
    }

    // Tail-skip renormalization: window of 2 tokens x 10 experts, tail_rank = 7.
    {
        std::vector<int32_t> res(32, -1);
        res[0] = 0; res[1] = 1; res[8] = 8;   // expert 8 is resident -> must NOT be skipped even at rank 8!
        // Token 0 routes expert 7 at rank 7 (miss), expert 8 at rank 8 (resident), expert 9 at rank 9 (miss, but token 1 routes 9 at rank 2!).
        const int32_t ids[20] = {
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
            0, 1, 9, 3, 4, 5, 6, 11, 12, 13
        };
        float w[20];
        for (int i = 0; i < 20; ++i) w[i] = 0.10f;
        renormalize_tail_skipped_weights(ids, w, res.data(), 2, 10, 32, 7);

        // Token 0: only rank 7 (expert 7) is skipped; rank 8 (expert 8) is resident and rank 9 (expert 9) has min_rank=2 on token 1!
        CHECK(w[7] == 0.0f);
        CHECK(w[8] > 0.10f && w[9] > 0.10f);
        float sum0 = 0.0f, sum1 = 0.0f;
        for (int r = 0; r < 10; ++r) { sum0 += w[r]; sum1 += w[10 + r]; }
        CHECK(std::fabs(sum0 - 1.0f) < 1e-6f);
        // Token 1: ranks 7, 8, 9 (experts 11, 12, 13) are all non-resident with min_rank >= 7 -> zeroed, sum preserved at 1.0f!
        CHECK(w[17] == 0.0f && w[18] == 0.0f && w[19] == 0.0f);
        CHECK(std::fabs(sum1 - 1.0f) < 1e-6f);
    }

    // ============ strata/core/moe_cal.hpp: MoE quality-ratio calibration host reference ============

    // Independent brute-force top-m softmax mass, so the checks below do not share the implementation's
    // selection code: sort probabilities descending, sum the top m, divide by the full mass.
    auto brute_mass = [](const std::vector<float>& logits, int n_expert, int m) {
        double mx = logits[0];
        for (int e = 1; e < n_expert; ++e) mx = std::max(mx, (double) logits[(size_t) e]);
        std::vector<double> ex((size_t) n_expert);
        double total = 0.0;
        for (int e = 0; e < n_expert; ++e) {
            ex[(size_t) e] = std::exp((double) logits[(size_t) e] - mx);
            total += ex[(size_t) e];
        }
        std::vector<int> idx((size_t) n_expert);
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(),
                         [&](int a, int b) { return ex[(size_t) a] > ex[(size_t) b]; });
        double s = 0.0;
        for (int i = 0; i < m; ++i) s += ex[(size_t) idx[(size_t) i]];
        return s / total;
    };

    // A. Invariant: ids are exactly the top-k_train -> alpha == 1, weights untouched.
    {
        constexpr int NE = 16, K = 8, KT = 8;
        std::mt19937 rng(4242u);
        std::vector<float> logits((size_t) NE);
        for (int e = 0; e < NE; ++e) logits[(size_t) e] = (float) e + (float) (rng() % 1000) / 1000.0f;  // unique by construction
        std::vector<int> order((size_t) NE);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return logits[(size_t) a] > logits[(size_t) b]; });
        std::vector<int> ids(order.begin(), order.begin() + K);   // exactly the top-8
        double s = 0.0;
        for (int e : ids) s += std::exp((double) logits[(size_t) e] - (double) logits[(size_t) order[0]]);
        std::vector<float> w((size_t) K);
        for (int i = 0; i < K; ++i)
            w[(size_t) i] = (float) (std::exp((double) logits[(size_t) ids[(size_t) i]] - (double) logits[(size_t) order[0]]) / s);
        const std::vector<float> before = w;
        token_alpha_calibrate(logits.data(), 1, NE, w.data(), ids.data(), K, KT);
        for (int i = 0; i < K; ++i) {
            const double rel = std::fabs((double) w[(size_t) i] - (double) before[(size_t) i]) / (double) before[(size_t) i];
            CHECK(rel < 1e-9);   // alpha == 1 within float round-off
        }
        CHECK(std::fabs(compute_mass_train(logits.data(), NE, KT) - brute_mass(logits, NE, KT)) < 1e-12);
    }

    // B. Reduction: k=4 served of k_train=8 trained -> alpha = mass(top-4)/mass(top-8) < 1.
    {
        constexpr int NE = 16, K = 4, KT = 8;
        std::mt19937 rng(77u);
        std::vector<float> logits((size_t) NE);
        for (int e = 0; e < NE; ++e) logits[(size_t) e] = (float) e + (float) (rng() % 1000) / 1000.0f;  // increasing -> top-4 are 15..12
        const int ids[4] = {15, 14, 13, 12};
        float w[4] = {0.4f, 0.3f, 0.2f, 0.1f};
        const double expect = brute_mass(logits, NE, K) / brute_mass(logits, NE, KT);
        CHECK(expect < 1.0);   // serving less than trained always loses mass
        token_alpha_calibrate(logits.data(), 1, NE, w, ids, K, KT);
        const double target[4] = {0.4, 0.3, 0.2, 0.1};
        for (int i = 0; i < 4; ++i)
            // weights are stored as float (one ULP at 0.4 is ~3e-8); compare to the double expectation at a
            // float-appropriate tolerance, not 1e-9.  The reference itself is checked bit-exact by the GPU parity test.
            CHECK(std::fabs((double) w[i] - target[i] * expect) < 1e-6);
        // hand-computed exact case: uniform logits -> mass(top-4)/mass(top-8) = 4/8 = 1/2 exactly
        const std::vector<float> uniform((size_t) NE, 0.0f);
        const int uids[4] = {0, 1, 2, 3};
        float uw[4] = {0.25f, 0.25f, 0.25f, 0.25f};
        token_alpha_calibrate(uniform.data(), 1, NE, uw, uids, K, KT);
        for (int i = 0; i < 4; ++i) CHECK(std::fabs((double) uw[i] - 0.125) < 1e-12);
    }

    // C. Expansion: k=16 served of k_train=8 trained -> alpha = mass(all)/mass(top-8) > 1.
    {
        constexpr int NE = 16, K = 16, KT = 8;
        std::mt19937 rng(31u);
        std::vector<float> logits((size_t) NE);
        for (int e = 0; e < NE; ++e) logits[(size_t) e] = (float) e + (float) (rng() % 1000) / 1000.0f;
        std::vector<int> ids((size_t) NE);
        std::iota(ids.begin(), ids.end(), 0);   // every expert served
        std::vector<float> w((size_t) NE, 0.0625f);   // uniform renormalised weights, sum 1
        const double expect = 1.0 / brute_mass(logits, NE, KT);   // mass(all) == 1
        CHECK(expect > 1.0);
        token_alpha_calibrate(logits.data(), 1, NE, w.data(), ids.data(), K, KT);
        for (int i = 0; i < K; ++i)
            CHECK(std::fabs((double) w[(size_t) i] - 0.0625 * expect) < 1e-6);   // float storage, see test B
    }

    // D. compute_mass_train vs brute-force sorted top-k on 200 random cases.
    {
        std::mt19937 rng(20261121u);
        std::uniform_real_distribution<float> unif(-5.0f, 5.0f);
        for (int iter = 0; iter < 200; ++iter) {
            const int ne = 1 + (int) (rng() % 40);
            const int kt = 1 + (int) (rng() % (unsigned) ne);
            std::vector<float> logits((size_t) ne);
            for (auto& v : logits) v = unif(rng);
            CHECK(std::fabs(compute_mass_train(logits.data(), ne, kt) - brute_mass(logits, ne, kt)) < 1e-12);
        }
    }

    // E. Env gates: STRATA_MOE_CAL / STRATA_MOE_K / STRATA_ROUTE_TAIL_SKIP interaction.
    {
        env_set("STRATA_MOE_CAL", "");
        env_set("STRATA_MOE_K", "");
        env_set("STRATA_ROUTE_TAIL_SKIP", "");
        CHECK(!moe_cal_enabled());
        CHECK(moe_k_override() == -1);
        CHECK(!moe_cal_active(8, 4));

        env_set("STRATA_MOE_CAL", "1");
        CHECK(moe_cal_enabled());
        env_set("STRATA_MOE_CAL", "token_alpha");
        CHECK(moe_cal_enabled());
        env_set("STRATA_MOE_CAL", "0");
        CHECK(!moe_cal_enabled());
        env_set("STRATA_MOE_CAL", "junk");
        CHECK(!moe_cal_enabled());

        env_set("STRATA_MOE_K", "12");
        CHECK(moe_k_override() == 12);
        env_set("STRATA_MOE_K", "0");
        CHECK(moe_k_override() == -1);
        env_set("STRATA_MOE_K", "-3");
        CHECK(moe_k_override() == -1);
        env_set("STRATA_MOE_K", "abc");
        CHECK(moe_k_override() == -1);

        env_set("STRATA_MOE_CAL", "token_alpha");
        CHECK(moe_cal_active(8, 4));       // r != k_train -> active
        CHECK(!moe_cal_active(8, 8));      // r == k_train, no tail-skip -> inactive
        env_set("STRATA_ROUTE_TAIL_SKIP", "7");
        CHECK(moe_cal_active(8, 8));       // tail-skip skipping -> active even at r == k_train
        env_set("STRATA_ROUTE_TAIL_SKIP", "");
        CHECK(!moe_cal_active(8, 8));      // rank 0 = not skipping
        env_set("STRATA_MOE_CAL", "");
        env_set("STRATA_ROUTE_TAIL_SKIP", "7");
        CHECK(!moe_cal_active(8, 8));      // gate off dominates tail-skip
    }

    if (fails == 0) std::printf("device_hits_plan_test: ok\n");
    return fails == 0 ? 0 : 1;
}


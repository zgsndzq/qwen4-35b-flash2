// src/core/gen_expert_policy_test.cpp - pure policy test for STRATA_EXP_GEN_CACHE (no GPU).
#include "strata/core/gen_expert_policy.hpp"

#include <cstdio>
#include <cstdlib>

using strata::core::GenExpertCfg;
using strata::core::GenExpertPolicy;
using strata::core::gen_expert_cache_enabled;

int main() {
    int checks = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) { std::fprintf(stderr, "gen_expert_policy_test FAILED: %s\n", what); std::exit(1); }
        ++checks;
    };
    check(gen_expert_cache_enabled("1"), "env=1 enables");
    check(!gen_expert_cache_enabled("0"), "env=0 disables");
    check(!gen_expert_cache_enabled(nullptr), "unset disables");
    check(!gen_expert_cache_enabled("10"), "env=10 is not exact 1");

    GenExpertPolicy p(4);
    std::vector<float> u = {2, 0, 0, 0};
    p.score_round(u, 1);
    check(u[0] > 2.0f && u[1] == 0.0f, "young generation leads");
    std::vector<float> u2 = {0, 0, 0, 0};
    p.score_round(u2, 2);
    check(u2[0] > 0.5f && u2[1] == 0.0f, "old generation remembers past use");

    GenExpertCfg cfg;
    cfg.gc_every = 2;
    cfg.gc_floor = 0.99f;   // old = 1*0.98 = 0.98 < floor -> cleared at round 2
    GenExpertPolicy p2(2, cfg);
    std::vector<float> a = {1, 0};
    p2.score_round(a, 1);
    std::vector<float> b = {0, 0};
    p2.score_round(b, 2);  // major GC: old < gc_floor cleared
    check(b[0] < 0.01f, "major GC clears cold old entries");

    std::printf("gen_expert_policy_test: %d checks passed\n", checks);
    return 0;
}

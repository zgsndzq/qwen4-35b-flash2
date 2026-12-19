// include/strata/program/bdone_drafts.hpp - the draft counters of a --batch slot in its BDONE line (#5890).
//
// With --batch-mtp the proposals are checked in the slot windows, and the engine counted them only in its totals ("strata batch: MTP proposals accepted N of M") and the
// log, so a response of a batch-path request read draft_n = 0 and draft_n_accepted = 0 while /metrics moved.  The slot now keeps its own counters (proposals checked, proposals
// kept since the admission) and its BDONE line carries them as ` drafts=<checked>:<kept>`; the server reads them like `read=<ms>`.  A slot that checked no proposal adds
// nothing (the line stays as it was, and an older server ignores a key it does not know).  Pure: no GPU.
#pragma once

#include <cstdint>
#include <string>

namespace strata::program {

inline std::string bdone_drafts_text(int64_t checked, int64_t kept) {
    if (checked <= 0) return std::string();
    if (kept < 0) kept = 0;
    if (kept > checked) kept = checked;
    return " drafts=" + std::to_string((long long) checked) + ":" + std::to_string((long long) kept);
}

/// The slot's share of the decode expert-cache lookups (keys the server reads like `read=` and `drafts=`).
/// A batch slot decodes inside the shared windows, whose cache counters are the engine's global counters;
/// the window step attributes each window's counts to its active slots by rows, and BDONE carries them here
/// so the server's per-request hit rate covers the slot's decode too (not just the admission token's DONE).
inline std::string bdone_stats_text(int64_t hits, int64_t lookups, int64_t offloaded) {
    if (lookups <= 0) return std::string();
    std::string s = " hits=" + std::to_string((long long) hits) + " lookups=" + std::to_string((long long) lookups);
    if (offloaded > 0) s += " offloaded=" + std::to_string((long long) offloaded);
    return s;
}

}  // namespace strata::program

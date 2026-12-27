// tests/hkv/kv_nvme_store_test.cpp - CPU/IO tests for HKV v0.2's bounded ring + NVMe archive store.
//
// Built host-only (STRATA_HKV_NO_CUDA): mapped allocations are plain aligned host memory and `flushed` is the host
// array itself. Exercises: attach geometry, flush -> archive bytes, worker request servicing (the kernel's path),
// ring wrap, read_pages across the archive/ring boundary, new-request reset, restart (fresh configure), verify mode.
#include "strata/hkv/kv_nvme_store.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

using namespace strata::hkv;

static int fails = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__); ++fails; } } while (0)

namespace {

constexpr int D = 256, NH = 2, P = 4;
constexpr size_t CODES = static_cast<size_t>(NH) * P * D;                 // 2048
constexpr size_t SCALES = static_cast<size_t>(NH) * P * (D / 64) * 2;     // 64
constexpr size_t VBYTES = static_cast<size_t>(NH) * P * ((D / 32) * 18);  // 1152
constexpr size_t PAYLOAD = CODES + SCALES + VBYTES;                       // 3264
constexpr int PAGE_BYTES = 4096;

struct Ring {
    std::vector<int8_t> k;
    std::vector<uint16_t> s;
    std::vector<uint8_t> v;
    explicit Ring(int pages) : k(static_cast<size_t>(pages) * CODES), s(static_cast<size_t>(pages) * SCALES / 2),
                               v(static_cast<size_t>(pages) * VBYTES) {}
};

// Deterministic page contents for (layer, page) placed into ring slot `slot`.
void fill_page(Ring& r, int slot, int layer, int page) {
    uint8_t* k = reinterpret_cast<uint8_t*>(r.k.data()) + static_cast<size_t>(slot) * CODES;
    uint8_t* s = reinterpret_cast<uint8_t*>(r.s.data()) + static_cast<size_t>(slot) * SCALES;
    uint8_t* v = r.v.data() + static_cast<size_t>(slot) * VBYTES;
    for (size_t i = 0; i < CODES; ++i) k[i] = static_cast<uint8_t>((page * 131 + i * 17 + layer * 7) & 0xFF);
    for (size_t i = 0; i < SCALES; ++i) s[i] = static_cast<uint8_t>((page * 29 + i * 3 + layer) & 0xFF);
    for (size_t i = 0; i < VBYTES; ++i) v[i] = static_cast<uint8_t>((page * 53 + i * 11 + layer * 5) & 0xFF);
}

void expected_record(int layer, int page, std::vector<uint8_t>& out) {
    out.assign(PAGE_BYTES, 0);
    for (size_t i = 0; i < CODES; ++i) out[i] = static_cast<uint8_t>((page * 131 + i * 17 + layer * 7) & 0xFF);
    for (size_t i = 0; i < SCALES; ++i) out[CODES + i] = static_cast<uint8_t>((page * 29 + i * 3 + layer) & 0xFF);
    for (size_t i = 0; i < VBYTES; ++i)
        out[CODES + SCALES + i] = static_cast<uint8_t>((page * 53 + i * 11 + layer * 5) & 0xFF);
}

bool page_matches_direct(KvNvmeStore& st, int layer, int page, std::vector<uint8_t>& buf) {
    if (!st.read_page_direct(layer, page, buf.data())) return false;
    std::vector<uint8_t> want;
    expected_record(layer, page, want);
    return std::memcmp(buf.data(), want.data(), PAYLOAD) == 0;
}

bool page_matches_direct_record(int layer, int page, const std::vector<uint8_t>& got) {
    std::vector<uint8_t> want;
    expected_record(layer, page, want);
    return std::memcmp(got.data(), want.data(), PAYLOAD) == 0;
}

// Inject a request the way copy_kernel does and wait for the worker to complete it.
bool worker_request(KvNvmeStore& st, int slot, int layer, int64_t block, std::vector<uint8_t>& got) {
    auto* r = st.req_host(slot);
    r->slot = 0;
    r->layer = layer;
    r->block = block;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    r->state = 1u;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (r->state != 2u) {
        if (std::chrono::steady_clock::now() > deadline) return false;
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    got.assign(st.data_host() + static_cast<size_t>(slot) * PAGE_BYTES,
               st.data_host() + static_cast<size_t>(slot + 1) * PAGE_BYTES);
    r->state = 0u;
    return true;
}

}  // namespace

int main() {
    const std::string dir = "E:/qwen4/.tmp/hkv_nvme_store_test";
    std::filesystem::remove_all(dir);
#if defined(_WIN32)
    _putenv_s("STRATA_HKV_VERIFY", "1");
    _putenv_s("STRATA_HKV_IDLE_US", "20");
#endif
    const int RING = 8;
    auto& st = KvNvmeStore::instance();
    st.configure(dir, 2, 1, RING);
    CHECK(st.enabled(), "store enabled after configure");
    CHECK(st.ring_pages() == RING, "ring pages from configure");

    Ring r0(RING), r1(RING);
    auto* d0 = st.attach_layer(0, 0, D, NH, P, r0.k.data(), r0.s.data(), r0.v.data());
    auto* d1 = st.attach_layer(0, 1, D, NH, P, r1.k.data(), r1.s.data(), r1.v.data());
    CHECK(d0 != nullptr && d1 != nullptr, "attach layers");
    if (d0 == nullptr || d1 == nullptr) return 1;
    CHECK(d0->page_bytes == PAGE_BYTES && d0->codes == static_cast<int>(CODES) &&
          d0->scales == static_cast<int>(SCALES) && d0->vbytes == static_cast<int>(VBYTES),
          "device geometry");
    CHECK(d0->ring_pages == RING && d0->layer == 0 && d1->layer == 1, "device ring/layer");
    CHECK(*d0->flushed == 0 && st.flushed_host(0) == 0, "flushed starts at 0");
    CHECK(st.page_size() == P, "page size recorded");
    CHECK(st.slice_pages() > 0 && st.slice_host() != nullptr && st.slice_dev() != nullptr, "slice buffer");

    // --- 1. flush 5 pages per layer and verify the archive records byte for byte (verify mode on) ---
    for (int b = 0; b < 5; ++b) {
        fill_page(r0, b, 0, b);
        fill_page(r1, b, 1, b);
    }
    st.flush(0, 20, nullptr, /*force=*/true);
    CHECK(st.flushed_host(0) == 5 && st.flushed_host(1) == 5, "flushed 5 pages");
    CHECK(st.flush_pages_count() == 10, "10 pages written");
    CHECK(st.verify_ok_count() == 10 && st.verify_bad_count() == 0, "verify read-back ok");
    CHECK(std::filesystem::exists(dir + "/L0_KV.blk") && std::filesystem::exists(dir + "/L1_KV.blk"),
          "archive files exist");
    std::vector<uint8_t> buf(PAGE_BYTES);
    for (int l = 0; l < 2; ++l)
        for (int b = 0; b < 5; ++b) CHECK(page_matches_direct(st, l, b, buf), "archived page matches ring");

    // --- 2. worker request path (what copy_kernel does for a block below flushed) ---
    std::vector<uint8_t> got;
    CHECK(worker_request(st, 0, 0, 3, got), "worker serviced request");
    CHECK(got.size() == PAGE_BYTES && page_matches_direct_record(0, 3, got), "worker data matches page 3");
    CHECK(worker_request(st, 5, 1, 4, got), "worker serviced layer 1 request");
    CHECK(page_matches_direct_record(1, 4, got), "worker data matches layer 1 page 4");
    CHECK(st.served_count() == 2, "served counter");

    // --- 3. read_pages across the archive/ring boundary: pages 0..3 flushed, 4,5 from ring ---
    fill_page(r0, 5, 0, 5);
    {
        std::vector<uint8_t> cd(2 * CODES), sd(2 * SCALES), vd(2 * VBYTES);
        CHECK(st.read_pages(0, 0, 4, 2, cd.data(), sd.data(), vd.data()), "read_pages mixed range");
        std::vector<uint8_t> want4, want5;
        expected_record(0, 4, want4);
        expected_record(0, 5, want5);
        CHECK(std::memcmp(cd.data(), want4.data(), CODES) == 0 &&
              std::memcmp(cd.data() + CODES, want5.data(), CODES) == 0, "mixed range K codes");
        CHECK(std::memcmp(sd.data(), want4.data() + CODES, SCALES) == 0 &&
              std::memcmp(sd.data() + SCALES, want5.data() + CODES, SCALES) == 0, "mixed range scales");
        CHECK(std::memcmp(vd.data(), want4.data() + CODES + SCALES, VBYTES) == 0 &&
              std::memcmp(vd.data() + VBYTES, want5.data() + CODES + SCALES, VBYTES) == 0, "mixed range V");
        CHECK(st.stage_pages_count() == 2, "stage_pages counter");
    }

    // --- 4. ring wrap: pages 5..12 flush from slots 5,6,7,0,1,2,3,4 ---
    for (int b = 5; b < 13; ++b) fill_page(r0, b % RING, 0, b);
    st.flush(0, 52, nullptr, /*force=*/true);   // 13 pages
    CHECK(st.flushed_host(0) == 13, "flushed 13 pages");
    for (int b = 5; b < 13; ++b) CHECK(page_matches_direct(st, 0, b, buf), "ring-wrap page in archive");
    CHECK(st.overflow_count() == 0, "no overflow for exactly ring_pages unflushed");

    // --- 5. new request reset: n_pages < flushed rewrites from page 0 ---
    for (int b = 0; b < 2; ++b) fill_page(r0, b, 0, 100 + b);
    st.flush(0, 8, nullptr, /*force=*/true);   // 2 pages < 13
    CHECK(st.flushed_host(0) == 2, "reset flushed to 2");
    auto page_has_seed = [&](int layer, int slot_page, int seed) {
        std::vector<uint8_t> g(PAGE_BYTES), want;
        expected_record(layer, seed, want);
        return st.read_page_direct(layer, slot_page, g.data()) && std::memcmp(g.data(), want.data(), PAYLOAD) == 0;
    };
    CHECK(page_has_seed(0, 0, 100) && page_has_seed(0, 1, 101), "reset rewrote pages 0..1");
    CHECK(st.flushed_host(1) == 2, "layer 1 reset too");
    // grow again: pages 2,3 overwritten from ring
    for (int b = 2; b < 4; ++b) fill_page(r0, b, 0, 100 + b);
    st.flush(0, 16, nullptr, /*force=*/true);   // 4 pages
    CHECK(st.flushed_host(0) == 4, "flushed 4 after growth");
    for (int b = 0; b < 4; ++b) CHECK(page_has_seed(0, b, 100 + b), "post-reset pages match");

    // --- 6. overflow guard: more unflushed pages than ring pages clamps instead of reading stale slots ---
    for (int b = 4; b < 4 + RING + 1; ++b) fill_page(r0, b % RING, 0, b);
    st.flush(0, 4 * (4 + RING + 1), nullptr, /*force=*/true);   // 13 pages, from=4, 9 unflushed > 8 ring pages
    CHECK(st.overflow_count() >= 1, "overflow detected");
    CHECK(st.flushed_host(0) == 4 + RING + 1, "flushed advanced after overflow");
    CHECK(page_matches_direct(st, 0, 4 + RING, buf), "newest page survived");

    // --- 7. shutdown + fresh configure (restart): flushed starts at 0 and pages are rewritten ---
    st.shutdown();
    CHECK(!st.enabled(), "disabled after shutdown");
    st.configure(dir, 1, 1, 4);
    CHECK(st.enabled() && st.ring_pages() == 4, "reconfigured");
    Ring rr(4);
    auto* dd = st.attach_layer(0, 0, D, NH, P, rr.k.data(), rr.s.data(), rr.v.data());
    CHECK(dd != nullptr, "attach after restart");
    CHECK(dd != nullptr && *dd->flushed == 0, "fresh flushed is 0 after restart");
    for (int b = 0; b < 3; ++b) fill_page(rr, b, 0, 500 + b);
    st.flush(0, 12, nullptr, /*force=*/true);
    CHECK(st.flushed_host(0) == 3, "restart flush 3");
    for (int b = 0; b < 3; ++b) {
        std::vector<uint8_t> want;
        expected_record(0, 500 + b, want);
        std::vector<uint8_t> gotp(PAGE_BYTES);
        CHECK(st.read_page_direct(0, b, gotp.data()) &&
              std::memcmp(gotp.data(), want.data(), PAYLOAD) == 0, "restart overwrote archive pages");
    }
    // --- 8. multi-slot: slot 1 has its own archive file and flushed count ---
    st.shutdown();
    st.configure(dir, 1, 2, RING);
    CHECK(st.n_slots() == 2, "two slots configured");
    Ring s0(RING), s1(RING);
    auto* e0 = st.attach_layer(0, 0, D, NH, P, s0.k.data(), s0.s.data(), s0.v.data());
    auto* e1 = st.attach_layer(1, 0, D, NH, P, s1.k.data(), s1.s.data(), s1.v.data());
    CHECK(e0 != nullptr && e1 != nullptr && e1->slot == 1 && e1->layer == 0, "attach slot 1");
    for (int b = 0; b < 3; ++b) {
        fill_page(s0, b, 0, 700 + b);
        fill_page(s1, b, 0, 900 + b);
    }
    st.flush(0, 12, nullptr, /*force=*/true);
    st.flush(1, 8, nullptr, /*force=*/true);
    CHECK(st.flushed_host(0, 0) == 3 && st.flushed_host(1, 0) == 2, "per-slot flushed counts");
    CHECK(std::filesystem::exists(dir + "/S1_L0_KV.blk"), "slot 1 archive file exists");
    {
        std::vector<uint8_t> got0(PAGE_BYTES), got1(PAGE_BYTES);
        CHECK(st.read_page_direct(0, 0, 1, got0.data()) && page_matches_direct_record(0, 701, got0),
              "slot 0 archive intact");
        CHECK(st.read_page_direct(1, 0, 1, got1.data()) && page_matches_direct_record(0, 901, got1),
              "slot 1 archive has its own bytes");
    }
    // --- 9. deferred high-water flush + stage_mib stats ---
    st.shutdown();
    st.configure(dir, 1, 1, 8);   // default flush_hw_pages_ = 4
    Ring dw(8);
    auto* ed = st.attach_layer(0, 0, D, NH, P, dw.k.data(), dw.s.data(), dw.v.data());
    CHECK(ed != nullptr, "attach deferred flush layer");
    for (int b = 0; b < 5; ++b) fill_page(dw, b, 0, 1200 + b);
    st.flush(0, 12, nullptr);   // 3 pages < 4: deferred (no SSD write yet)
    CHECK(st.flushed_host(0, 0) == 0, "deferred flush skips below high water");
    {
        std::vector<uint8_t> cd(2 * CODES), sd(2 * SCALES), vd(2 * VBYTES);
        CHECK(st.read_pages(0, 0, 1, 2, cd.data(), sd.data(), vd.data()), "read_pages from unflushed ring");
        CHECK(st.stats().find("stage_mib=0.00") == std::string::npos, "stage_mib updated by read_pages");
    }
    st.flush(0, 16, nullptr);   // 4 pages >= 4: flushes now
    CHECK(st.flushed_host(0, 0) == 4, "deferred flush fires at high water");
    st.flush(0, 20, nullptr, /*force=*/true);
    CHECK(st.flushed_host(0, 0) == 5, "force flush writes remaining page");
    st.shutdown();
    std::filesystem::remove_all(dir);

    if (fails == 0) std::printf("kv_nvme_store_test: PASS\n");
    else std::printf("kv_nvme_store_test: FAIL (%d)\n", fails);
    return fails == 0 ? 0 : 1;
}

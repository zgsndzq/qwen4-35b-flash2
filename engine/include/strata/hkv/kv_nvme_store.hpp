// include/strata/hkv/kv_nvme_store.hpp - HKV v0.2: bounded pinned ring + NVMe archive for the streamed K8V4 KV.
//
// Replaces the full pinned host copy (1.00 GiB on Qwen4 35B A3B) with a bounded pinned ring per QSA layer plus a
// bit-exact per-layer NVMe archive:
//   * Append kernels write the new cells into the ring slot `page % ring_pages` (host.ring_rows).
//   * After every committed page (decode) or prompt chunk (prefill), `flush` copies completed pages from the ring
//     into `L<l>_KV.blk` (one 4096-byte record per page: K int8 codes | K fp16 scales | rotated Q4_0 V | pad) and
//     publishes the new flushed page count to the device.
//   * On a resolve miss, `copy_kernel` (kv_stream.cu) reads blocks below the flushed count from the archive through
//     pinned request/staging records serviced by this store's worker thread, and blocks at/above it from the ring.
//   * The prompt path stages each layer's prefix [0, p0) pages from the archive through a shared pinned slice
//     buffer (read_pages + kv_stage_from_host).
//
// Host-only unit tests define STRATA_HKV_NO_CUDA: the mapped allocations are ordinary aligned host memory and
// `flushed` is the host array itself.
#pragma once

#include "strata/kernels/kv_nvme.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#if !defined(STRATA_HKV_NO_CUDA)
#include <cuda_runtime.h>
#endif

namespace strata::hkv {

class KvNvmeStore {
public:
    static constexpr int kAlign = 4096;
    static constexpr int kBatch = 64;   ///< pages per archive read/write syscall

    static KvNvmeStore& instance() {
        static KvNvmeStore s;
        return s;
    }

    /// Enable the store for `dir`, `n_layers` QSA layers and `n_slots` sessions (0: the solo/main session, b+1:
    /// batch slot b). Ring size defaults to 2304 pages (an 8192-token prompt chunk is 2048 pages plus margin);
    /// STRATA_HKV_RING_PAGES overrides it.
    void configure(const std::string& dir, int n_layers, int n_slots = 1, int ring_pages = 0) {
        std::lock_guard<std::mutex> g(mu_);
        if (enabled_.load(std::memory_order_acquire)) return;
        if (dir.empty() || n_layers <= 0) return;
        dir_ = dir;
        n_layers_ = n_layers;
        n_slots_ = n_slots > 0 ? n_slots : 1;
        ring_pages_ = ring_pages > 0 ? ring_pages : 2304;
        if (const char* rp = std::getenv("STRATA_HKV_RING_PAGES"); rp != nullptr && rp[0] != '\0') {
            const int v = std::atoi(rp);
            if (v > 0) ring_pages_ = v;
        }
        const char* ve = std::getenv("STRATA_HKV_VERIFY");
        verify_ = ve != nullptr && ve[0] == '1';
        const char* fec = std::getenv("STRATA_HKV_FLUSH_EACH_COMMIT");
        flush_each_commit_ = fec != nullptr && fec[0] == '1';
        flush_hw_pages_ = std::max(1, ring_pages_ / 2);
        if (const char* hw = std::getenv("STRATA_HKV_FLUSH_HW_PAGES"); hw != nullptr && hw[0] != '\0') {
            const int v = std::atoi(hw);
            if (v > 0 && v <= ring_pages_) flush_hw_pages_ = v;
        }
        const size_t total = static_cast<size_t>(n_slots_) * static_cast<size_t>(n_layers);
        layers_.assign(total, Layer{});
        devs_.assign(total, strata::kernels::KvNvmeDev{});
        flushed_h_.assign(total, 0);
        std::error_code ec;
        std::filesystem::create_directories(dir_, ec);
        enabled_.store(true, std::memory_order_release);
    }

    bool enabled() const { return enabled_.load(std::memory_order_acquire); }
    int ring_pages() const { return ring_pages_; }
    int n_layers() const { return n_layers_; }
    int n_slots() const { return n_slots_; }
    int page_size() const { return page_size_; }
    const std::string& dir() const { return dir_; }

    /// Attach one (slot, layer)'s ring (CPU pointers to the three host arrays) and return the device descriptor the
    /// resolve kernel takes. The first call allocates the request/staging arrays and starts the worker thread.
    strata::kernels::KvNvmeDev* attach_layer(int slot, int layer, int head_dim, int head_kv, int page_size,
                                             const void* k_cpu, const void* k_scale_cpu, const void* v_cpu) {
        if (!enabled() || slot < 0 || slot >= n_slots_ || layer < 0 || layer >= n_layers_) return nullptr;
        std::lock_guard<std::mutex> g(mu_);
        if (!init_device_locked(head_dim, head_kv, page_size)) return nullptr;
        const size_t idx = index_of(slot, layer);
        Layer& L = layers_[idx];
        if (L.attached) return &devs_[idx];
        if (flushed_h_[idx] != 0) {
            flushed_h_[idx] = 0;
            publish_flushed_locked();
        }
        L.k_cpu = static_cast<const uint8_t*>(k_cpu);
        L.s_cpu = static_cast<const uint8_t*>(k_scale_cpu);
        L.v_cpu = static_cast<const uint8_t*>(v_cpu);
        L.codes = codes_;
        L.scales = scales_;
        L.vbytes = vbytes_;
        if (!open_layer_locked(L, slot, layer)) return nullptr;
        L.attached = true;
        auto& d = devs_[idx];
        d.slot = slot;
        d.layer = layer;
        d.reqs = reqs_dev_;
        d.data = data_dev_;
        d.flushed = flushed_dev_ + idx;
        d.n_req = n_req_;
        d.page_bytes = page_bytes_;
        d.codes = codes_;
        d.scales = scales_;
        d.vbytes = vbytes_;
        d.ring_pages = ring_pages_;
        ++attached_;
        if (attached_ == 1) {
            std::printf("INFO hkv_store: dir=%s layers=%d slots=%d ring_pages=%d page_bytes=%d ring_mib_per_layer=%.2f "
                        "slice_pages=%lld slice_mib=%.2f verify=%d (v0.2: pinned ring + NVMe archive)\n",
                        dir_.c_str(), n_layers_, n_slots_, ring_pages_, page_bytes_,
                        static_cast<double>(ring_pages_) * static_cast<double>(payload_) / 1048576.0,
                        static_cast<long long>(slice_pages_),
                        static_cast<double>(slice_pages_) * static_cast<double>(payload_) / 1048576.0,
                        verify_ ? 1 : 0);
        }
        return &d;
    }

    /// Detach one (slot, layer) before its session's ring memory is released.
    void detach_layer(int slot, int layer) {
        if (!enabled() || slot < 0 || slot >= n_slots_ || layer < 0 || layer >= n_layers_) return;
        std::lock_guard<std::mutex> g(mu_);
        const size_t idx = index_of(slot, layer);
        Layer& L = layers_[idx];
        if (!L.attached) return;
        close_layer_locked(L);
        if (attached_ > 0) --attached_;
        if (flushed_h_[idx] != 0) {
            flushed_h_[idx] = 0;
            publish_flushed_locked();
        }
    }

    /// New sequence: pages below the old flushed count are no longer valid on NVMe until re-flushed.
    void reset_flushed(int slot, int layer, void* stream) {
        (void) stream;
        if (!enabled() || slot < 0 || slot >= n_slots_ || layer < 0 || layer >= n_layers_) return;
        std::lock_guard<std::mutex> g(mu_);
        const size_t idx = index_of(slot, layer);
        if (!device_ready_ || flushed_h_[idx] == 0) return;
        flushed_h_[idx] = 0;
        publish_flushed_locked();
    }

    /// Write completed pages [flushed, committed_tokens / page_size) of every attached layer of `slot` from the ring
    /// to the archive, then publish the new flushed count.
    ///
    /// SSD priority: unless `force` is true (or STRATA_HKV_FLUSH_EACH_COMMIT=1), decode commits defer flushing until
    /// an attached layer reaches `flush_hw_pages_` (default `ring_pages_ / 2`), avoiding a stream sync and unbuffered
    /// SSD writes on every decode window while hot PLE / HKV miss reads share the same drive.
    void flush(int slot, int64_t committed_tokens, void* stream, bool force = false) {
        if (!enabled() || slot < 0 || slot >= n_slots_) return;
        const int64_t n_pages = page_size_ > 0 ? committed_tokens / page_size_ : 0;
        if (!device_ready_) return;
        const bool eager = force || flush_each_commit_;
        {
            bool need = false;
            for (int l = 0; l < n_layers_; ++l) {
                const size_t idx = index_of(slot, l);
                if (!layers_[idx].attached) continue;
                const int64_t cur = flushed_h_[idx];
                if (n_pages < cur) {
                    need = true;
                    break;
                }
                if (eager) {
                    if (cur != n_pages) {
                        need = true;
                        break;
                    }
                } else if (n_pages - cur >= flush_hw_pages_) {
                    need = true;
                    break;
                }
            }
            if (!need) return;
        }
        // Synchronise before taking any lock: a resolve kernel may be spinning on the worker thread.
#if !defined(STRATA_HKV_NO_CUDA)
        if (cudaStreamSynchronize(static_cast<cudaStream_t>(stream)) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
#else
        (void) stream;
#endif
        std::unique_lock<std::mutex> g(mu_);
        if (!device_ready_) return;
        bool any = false;
        for (int l = 0; l < n_layers_; ++l) {
            const size_t idx = index_of(slot, l);
            Layer& L = layers_[idx];
            if (!L.attached) continue;
            int64_t from = flushed_h_[idx];
            if (n_pages < from) from = 0;   // new request: overwrite the archive from page 0
            if (n_pages - from > ring_pages_) {
                std::fprintf(stderr, "hkv_store: slot %d layer %d: ring overflow (%lld unflushed pages > %d ring pages); "
                                     "dropping the oldest\n", slot, l, static_cast<long long>(n_pages - from),
                             ring_pages_);
                from = n_pages - ring_pages_;
                ++overflow_;
            }
            if (from >= n_pages) continue;
            for (int64_t b = from; b < n_pages;) {
                // Prioritize hot GPU miss refills over background archive writes on the shared NVMe drive.
                if (has_pending_req_locked()) {
                    g.unlock();
                    std::this_thread::yield();
                    g.lock();
                    if (!device_ready_) return;
                }
                const int64_t n = std::min<int64_t>(kBatch, n_pages - b);
                for (int64_t i = 0; i < n; ++i) {
                    const int64_t rs = (b + i) % ring_pages_;
                    uint8_t* dst = write_buf_ + static_cast<size_t>(i) * page_bytes_;
                    std::memcpy(dst, L.k_cpu + static_cast<size_t>(rs) * L.codes, static_cast<size_t>(L.codes));
                    std::memcpy(dst + codes_, L.s_cpu + static_cast<size_t>(rs) * L.scales,
                                static_cast<size_t>(L.scales));
                    std::memcpy(dst + codes_ + scales_, L.v_cpu + static_cast<size_t>(rs) * L.vbytes,
                                static_cast<size_t>(L.vbytes));
                    std::memset(dst + payload_, 0, static_cast<size_t>(page_bytes_ - payload_));
                }
                if (!write_range_locked(L, b, n, write_buf_)) {
                    std::fprintf(stderr, "hkv_store: slot %d layer %d: write of pages %lld..%lld failed\n", slot, l,
                                 static_cast<long long>(b), static_cast<long long>(b + n));
                    ++io_errors_;
                    break;
                }
                flush_pages_ += n;
                flush_bytes_ += static_cast<uint64_t>(n) * static_cast<uint64_t>(page_bytes_);
                if (verify_) {
                    if (read_range_locked(L, b, n, verify_buf_)) {
                        for (int64_t i = 0; i < n; ++i) {
                            if (std::memcmp(verify_buf_ + static_cast<size_t>(i) * page_bytes_,
                                            write_buf_ + static_cast<size_t>(i) * page_bytes_,
                                            static_cast<size_t>(payload_)) == 0)
                                ++verify_ok_;
                            else
                                ++verify_bad_;
                        }
                    } else {
                        verify_bad_ += n;
                    }
                }
                b += n;
            }
            flushed_h_[idx] = n_pages;
            any = true;
        }
        if (any) publish_flushed_locked();
    }

    /// Rewind (slot, layer) to `committed_tokens` after a checkpoint restore: pages from committed_tokens / page_size
    /// on are rewritten from the ring as the new tokens arrive. A partial page's valid cells are restored from the
    /// archive into its ring slot first, because the ring may have wrapped past them.
    void rewind(int slot, int layer, int64_t committed_tokens) {
        if (!enabled() || slot < 0 || slot >= n_slots_ || layer < 0 || layer >= n_layers_) return;
        std::lock_guard<std::mutex> g(mu_);
        if (!device_ready_) return;
        const size_t idx = index_of(slot, layer);
        Layer& L = layers_[idx];
        if (!L.attached) return;
        const int64_t n_pages = page_size_ > 0 ? committed_tokens / page_size_ : 0;
        if (n_pages >= flushed_h_[idx]) return;
        if (committed_tokens % page_size_ != 0) {
            if (read_range_locked(L, n_pages, 1, read_buf_)) {
                const int64_t rs = n_pages % ring_pages_;
                std::memcpy(const_cast<uint8_t*>(L.k_cpu) + static_cast<size_t>(rs) * L.codes, read_buf_,
                            static_cast<size_t>(L.codes));
                std::memcpy(const_cast<uint8_t*>(L.s_cpu) + static_cast<size_t>(rs) * L.scales, read_buf_ + codes_,
                            static_cast<size_t>(L.scales));
                std::memcpy(const_cast<uint8_t*>(L.v_cpu) + static_cast<size_t>(rs) * L.vbytes,
                            read_buf_ + codes_ + scales_, static_cast<size_t>(L.vbytes));
            }
        }
        flushed_h_[idx] = n_pages;
        publish_flushed_locked();
    }

    /// Snapshot restore: write full pages [b0, b0+n) from packed host arrays into the archive (does not change the
    /// flushed count).
    bool write_archive_pages(int slot, int layer, int64_t b0, int64_t n, const void* codes, const void* scales,
                             const void* v) {
        if (!enabled() || slot < 0 || slot >= n_slots_ || layer < 0 || layer >= n_layers_ || n <= 0) return false;
        std::lock_guard<std::mutex> g(mu_);
        if (!device_ready_) return false;
        const size_t idx = index_of(slot, layer);
        Layer& L = layers_[idx];
        if (!L.attached) return false;
        const uint8_t* c = static_cast<const uint8_t*>(codes);
        const uint8_t* s = static_cast<const uint8_t*>(scales);
        const uint8_t* vb = static_cast<const uint8_t*>(v);
        for (int64_t i = 0; i < n;) {
            const int64_t cnt = std::min<int64_t>(kBatch, n - i);
            for (int64_t j = 0; j < cnt; ++j) {
                uint8_t* dst = write_buf_ + static_cast<size_t>(j) * page_bytes_;
                std::memcpy(dst, c + static_cast<size_t>(i + j) * L.codes, static_cast<size_t>(L.codes));
                std::memcpy(dst + codes_, s + static_cast<size_t>(i + j) * L.scales, static_cast<size_t>(L.scales));
                std::memcpy(dst + codes_ + scales_, vb + static_cast<size_t>(i + j) * L.vbytes,
                            static_cast<size_t>(L.vbytes));
                std::memset(dst + payload_, 0, static_cast<size_t>(page_bytes_ - payload_));
            }
            if (!write_range_locked(L, b0 + i, cnt, write_buf_)) {
                ++io_errors_;
                return false;
            }
            flush_pages_ += cnt;
            flush_bytes_ += static_cast<uint64_t>(cnt) * static_cast<uint64_t>(page_bytes_);
            i += cnt;
        }
        return true;
    }

    /// Snapshot restore: place one page (packed host arrays) into its ring slot.
    void write_ring_page(int slot, int layer, int64_t page, const void* codes, const void* scales, const void* v) {
        if (!enabled() || slot < 0 || slot >= n_slots_ || layer < 0 || layer >= n_layers_) return;
        std::lock_guard<std::mutex> g(mu_);
        if (!device_ready_) return;
        const size_t idx = index_of(slot, layer);
        Layer& L = layers_[idx];
        if (!L.attached) return;
        const int64_t rs = page % ring_pages_;
        std::memcpy(const_cast<uint8_t*>(L.k_cpu) + static_cast<size_t>(rs) * L.codes, codes,
                    static_cast<size_t>(L.codes));
        std::memcpy(const_cast<uint8_t*>(L.s_cpu) + static_cast<size_t>(rs) * L.scales, scales,
                    static_cast<size_t>(L.scales));
        std::memcpy(const_cast<uint8_t*>(L.v_cpu) + static_cast<size_t>(rs) * L.vbytes, v,
                    static_cast<size_t>(L.vbytes));
    }

    /// Publish an explicit flushed page count for (slot, layer) after an archive import.
    void set_flushed(int slot, int layer, int64_t pages) {
        if (!enabled() || slot < 0 || slot >= n_slots_ || layer < 0 || layer >= n_layers_) return;
        std::lock_guard<std::mutex> g(mu_);
        if (!device_ready_) return;
        flushed_h_[index_of(slot, layer)] = pages;
        publish_flushed_locked();
    }

    /// Read pages [b0, b0+n) into three packed host arrays (codes, scales, V). Pages below the flushed count come
    /// from the NVMe archive; pages at or above it come from the ring. Synchronous (prompt staging / snapshot save).
    bool read_pages(int slot, int layer, int64_t b0, int64_t n, void* codes_dst, void* scales_dst, void* v_dst) {
        if (!enabled() || slot < 0 || slot >= n_slots_ || layer < 0 || layer >= n_layers_ || n <= 0 || b0 < 0)
            return false;
        std::lock_guard<std::mutex> g(mu_);
        if (!device_ready_) return false;
        const size_t idx = index_of(slot, layer);
        Layer& L = layers_[idx];
        if (!L.attached) return false;
        const int64_t flushed = flushed_h_[idx];
        uint8_t* cd = static_cast<uint8_t*>(codes_dst);
        uint8_t* sd = static_cast<uint8_t*>(scales_dst);
        uint8_t* vd = static_cast<uint8_t*>(v_dst);
        for (int64_t i = 0; i < n;) {
            const int64_t b = b0 + i;
            if (b < flushed) {
                int64_t cnt = std::min<int64_t>({n - i, flushed - b, static_cast<int64_t>(kBatch)});
                if (!read_range_locked(L, b, cnt, read_buf_)) return false;
                for (int64_t j = 0; j < cnt; ++j) {
                    const uint8_t* p = read_buf_ + static_cast<size_t>(j) * page_bytes_;
                    const int64_t d = i + j;
                    std::memcpy(cd + static_cast<size_t>(d) * L.codes, p, static_cast<size_t>(L.codes));
                    std::memcpy(sd + static_cast<size_t>(d) * L.scales, p + codes_, static_cast<size_t>(L.scales));
                    std::memcpy(vd + static_cast<size_t>(d) * L.vbytes, p + codes_ + scales_,
                                static_cast<size_t>(L.vbytes));
                }
                i += cnt;
            } else {
                const int64_t slot = b % ring_pages_;
                std::memcpy(cd + static_cast<size_t>(i) * L.codes, L.k_cpu + static_cast<size_t>(slot) * L.codes,
                            static_cast<size_t>(L.codes));
                std::memcpy(sd + static_cast<size_t>(i) * L.scales, L.s_cpu + static_cast<size_t>(slot) * L.scales,
                            static_cast<size_t>(L.scales));
                std::memcpy(vd + static_cast<size_t>(i) * L.vbytes, L.v_cpu + static_cast<size_t>(slot) * L.vbytes,
                            static_cast<size_t>(L.vbytes));
                ++i;
            }
        }
        stage_pages_ += n;
        stage_bytes_ += static_cast<uint64_t>(n) * static_cast<uint64_t>(page_bytes_);
        return true;
    }
    void add_stage_pages(int64_t n) { stage_bytes_ += static_cast<uint64_t>(std::max<int64_t>(0, n)) * static_cast<uint64_t>(page_bytes_); }

    int64_t slice_pages() const { return slice_pages_; }
    void* slice_host() const { return slice_host_; }
    void* slice_dev() const { return slice_dev_; }

    std::string stats() const {
        char buf[512];
        std::snprintf(buf, sizeof buf,
                      "hkv_v02=1 dir=%s layers=%d slots=%d ring_pages=%d served=%lld flush_pages=%lld flush_mib=%.2f "
                      "stage_pages=%lld stage_mib=%.2f verify_ok=%lld verify_bad=%lld io_errors=%lld overflow=%lld",
                      dir_.c_str(), n_layers_, n_slots_, ring_pages_, static_cast<long long>(served_.load()),
                      static_cast<long long>(flush_pages_.load()),
                      static_cast<double>(flush_bytes_.load()) / 1048576.0,
                      static_cast<long long>(stage_pages_.load()),
                      static_cast<double>(stage_bytes_.load()) / 1048576.0,
                      static_cast<long long>(verify_ok_.load()), static_cast<long long>(verify_bad_.load()),
                      static_cast<long long>(io_errors_.load()), static_cast<long long>(overflow_.load()));
        return buf;
    }

    /// Stop the worker, close the files and release every allocation. Only for tests / process teardown.
    void shutdown() {
        stop_.store(true, std::memory_order_release);
        if (worker_.joinable()) worker_.join();
        std::lock_guard<std::mutex> g(mu_);
        for (auto& L : layers_) close_layer_locked(L);
        free_mapped(reqs_host_, reqs_dev_);
        free_mapped(data_host_, data_dev_);
        free_mapped(slice_host_, slice_dev_);
        reqs_host_ = reqs_dev_ = nullptr;
        data_host_ = data_dev_ = nullptr;
        slice_host_ = slice_dev_ = nullptr;
#if !defined(STRATA_HKV_NO_CUDA)
        if (flushed_dev_ != nullptr && flushed_dev_ != flushed_h_.data()) cudaFree(flushed_dev_);
#endif
        flushed_dev_ = nullptr;
        free_aligned(write_buf_);
        free_aligned(read_buf_);
        free_aligned(verify_buf_);
        write_buf_ = read_buf_ = verify_buf_ = nullptr;
#if defined(_WIN32)
        for (HANDLE e : evs_)
            if (e != nullptr) CloseHandle(e);
        evs_.clear();
        ovs_.clear();
#endif
        layers_.clear();
        devs_.clear();
        flushed_h_.clear();
        dir_.clear();
        n_layers_ = 0;
        n_slots_ = 0;
        page_size_ = 0;
        device_ready_ = false;
        attached_ = 0;
        stop_.store(false, std::memory_order_release);
        enabled_.store(false, std::memory_order_release);
    }

    // ---- test / diagnostic accessors ----
    strata::kernels::KvNvmeReq* req_host(int i) { return &reqs_host_[static_cast<size_t>(i)]; }
    const uint8_t* data_host() const { return data_host_; }
    int64_t flushed_host(int layer) const { return flushed_host(0, layer); }
    int64_t flushed_host(int slot, int layer) const {
        const size_t idx = static_cast<size_t>(slot) * static_cast<size_t>(n_layers_) + static_cast<size_t>(layer);
        return idx < flushed_h_.size() ? flushed_h_[idx] : 0;
    }
    int64_t flushed_pages() const { return flushed_h_.empty() ? 0 : flushed_h_[0]; }
    int page_bytes() const { return page_bytes_; }
    int64_t served_count() const { return served_.load(); }
    int64_t flush_pages_count() const { return flush_pages_.load(); }
    int64_t verify_ok_count() const { return verify_ok_.load(); }
    int64_t verify_bad_count() const { return verify_bad_.load(); }
    int64_t overflow_count() const { return overflow_.load(); }
    int64_t stage_pages_count() const { return stage_pages_.load(); }
    bool read_page_direct(int layer, int64_t b, void* dst) { return read_page_direct(0, layer, b, dst); }
    bool read_page_direct(int slot, int layer, int64_t b, void* dst) {
        std::lock_guard<std::mutex> g(mu_);
        if (!device_ready_ || slot < 0 || slot >= n_slots_ || layer < 0 || layer >= n_layers_) return false;
        Layer& L = layers_[index_of(slot, layer)];
        if (!L.attached) return false;
        if (!read_range_locked(L, b, 1, read_buf_)) return false;
        std::memcpy(dst, read_buf_, static_cast<size_t>(page_bytes_));
        return true;
    }

private:
    struct Layer {
#if defined(_WIN32)
        HANDLE h = INVALID_HANDLE_VALUE;    ///< synchronous handle (flush / prompt staging / direct reads)
        HANDLE oh = INVALID_HANDLE_VALUE;   ///< FILE_FLAG_OVERLAPPED handle for the worker's batched miss reads
#else
        int fd = -1;
#endif
        const uint8_t* k_cpu = nullptr;
        const uint8_t* s_cpu = nullptr;
        const uint8_t* v_cpu = nullptr;
        int64_t codes = 0, scales = 0, vbytes = 0;
        bool attached = false;
    };

    KvNvmeStore() = default;
    ~KvNvmeStore() { /* process teardown: worker detached only if never shut down */ }

    static size_t round_up(size_t n, size_t a) { return (n + a - 1) / a * a; }
    size_t index_of(int slot, int layer) const {
        return static_cast<size_t>(slot) * static_cast<size_t>(n_layers_) + static_cast<size_t>(layer);
    }

    static void* alloc_aligned(size_t bytes, size_t align) {
        const size_t sz = round_up(std::max<size_t>(bytes, 1), align);
#if defined(_WIN32)
        return _aligned_malloc(sz, align);
#else
        void* p = nullptr;
        return posix_memalign(&p, align, sz) == 0 ? p : nullptr;
#endif
    }
    static void free_aligned(void* p) {
#if defined(_WIN32)
        _aligned_free(p);
#else
        std::free(p);
#endif
    }

    void* alloc_mapped(size_t bytes, void** dev_out) {
        const size_t sz = round_up(std::max<size_t>(bytes, 1), static_cast<size_t>(kAlign));
#if defined(STRATA_HKV_NO_CUDA)
        void* h = alloc_aligned(sz, static_cast<size_t>(kAlign));
        if (h != nullptr) std::memset(h, 0, sz);
        *dev_out = h;
        return h;
#else
        void* h = nullptr;
        if (cudaHostAlloc(&h, sz, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        std::memset(h, 0, sz);
        void* d = nullptr;
        if (cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            cudaFreeHost(h);
            return nullptr;
        }
        *dev_out = d;
        return h;
#endif
    }

    void free_mapped(void* host, void* dev) {
        if (host == nullptr) return;
#if defined(STRATA_HKV_NO_CUDA)
        (void) dev;
        free_aligned(host);
#else
        (void) dev;
        cudaFreeHost(host);
#endif
    }

    bool init_device_locked(int head_dim, int head_kv, int page_size) {
        const int64_t codes = static_cast<int64_t>(head_kv) * page_size * head_dim;
        const int64_t scales = static_cast<int64_t>(head_kv) * page_size * (head_dim / 64) * 2;
        const int64_t vbytes = static_cast<int64_t>(head_kv) * page_size * (head_dim / 32) * 18;
        const int64_t payload = codes + scales + vbytes;
        const int page_bytes = static_cast<int>(round_up(static_cast<size_t>(payload), static_cast<size_t>(kAlign)));
        if (device_ready_) {
            if (codes_ != codes || scales_ != scales || vbytes_ != vbytes || page_size_ != page_size) {
                std::fprintf(stderr, "hkv_store: attach geometry mismatch\n");
                return false;
            }
            return true;
        }
        if (page_bytes <= 0) return false;
        codes_ = codes;
        scales_ = scales;
        vbytes_ = vbytes;
        payload_ = payload;
        page_bytes_ = page_bytes;
        page_size_ = page_size;
        n_req_ = 128;
        slice_pages_ = 1024;
        void* reqs_dev = nullptr;
        reqs_host_ = static_cast<strata::kernels::KvNvmeReq*>(alloc_mapped(
            static_cast<size_t>(n_req_) * sizeof(strata::kernels::KvNvmeReq), &reqs_dev));
        if (reqs_host_ == nullptr) return false;
        reqs_dev_ = static_cast<strata::kernels::KvNvmeReq*>(reqs_dev);
        void* data_dev = nullptr;
        data_host_ = static_cast<uint8_t*>(alloc_mapped(
            static_cast<size_t>(n_req_) * static_cast<size_t>(page_bytes_), &data_dev));
        if (data_host_ == nullptr) return false;
        data_dev_ = static_cast<uint8_t*>(data_dev);
        void* slice_dev = nullptr;
        slice_host_ = alloc_mapped(static_cast<size_t>(slice_pages_) * static_cast<size_t>(payload_), &slice_dev);
        if (slice_host_ == nullptr) return false;
        slice_dev_ = slice_dev;
#if defined(STRATA_HKV_NO_CUDA)
        flushed_dev_ = flushed_h_.data();
#else
        int32_t* fd = nullptr;
        const size_t total = static_cast<size_t>(n_slots_) * static_cast<size_t>(n_layers_);
        if (cudaMalloc(&fd, total * sizeof(int32_t)) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        cudaMemset(fd, 0, total * sizeof(int32_t));
        flushed_dev_ = fd;
#endif
        // Unbuffered file I/O requires page-aligned buffers; batching kBatch pages per syscall keeps prompt staging
        // and flush at NVMe speed instead of one 4 KiB command per page.
        const size_t batch_bytes = static_cast<size_t>(kBatch) * static_cast<size_t>(page_bytes_);
        write_buf_ = static_cast<uint8_t*>(alloc_aligned(batch_bytes, kAlign));
        read_buf_ = static_cast<uint8_t*>(alloc_aligned(batch_bytes, kAlign));
        verify_buf_ = verify_ ? static_cast<uint8_t*>(alloc_aligned(batch_bytes, kAlign)) : nullptr;
        if (write_buf_ == nullptr || read_buf_ == nullptr || (verify_ && verify_buf_ == nullptr)) return false;
#if defined(_WIN32)
        ovs_.resize(static_cast<size_t>(n_req_));
        evs_.resize(static_cast<size_t>(n_req_));
        for (int i = 0; i < n_req_; ++i) {
            evs_[static_cast<size_t>(i)] = CreateEventA(nullptr, TRUE, FALSE, nullptr);
            if (evs_[static_cast<size_t>(i)] == nullptr) return false;
        }
#endif
        device_ready_ = true;
        stop_.store(false, std::memory_order_release);
        worker_ = std::thread([this] { worker_loop(); });
        return true;
    }

    bool open_layer_locked(Layer& L, int slot, int layer) {
        const std::string path = dir_ + (slot == 0 ? "/L" + std::to_string(layer) + "_KV.blk"
                                                  : "/S" + std::to_string(slot) + "_L" + std::to_string(layer) + "_KV.blk");
#if defined(_WIN32)
        DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING;
        L.h = CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr, OPEN_ALWAYS, flags,
                          nullptr);
        if (L.h == INVALID_HANDLE_VALUE) {
            flags = FILE_ATTRIBUTE_NORMAL;
            L.h = CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr, OPEN_ALWAYS, flags,
                              nullptr);
        }
        if (L.h == INVALID_HANDLE_VALUE) {
            std::fprintf(stderr, "hkv_store: cannot open %s (err=%lu)\n", path.c_str(),
                         static_cast<unsigned long>(GetLastError()));
            return false;
        }
        // Second, overlapped handle for the worker's batched positional reads (the sync handle above serves flush and
        // prompt staging). Concurrent overlapped ReadFile calls on one handle give the worker an NVMe queue depth.
        DWORD oflags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING;
        L.oh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, oflags,
                           nullptr);
        if (L.oh == INVALID_HANDLE_VALUE) {
            oflags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED;
            L.oh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                               oflags, nullptr);
        }
        if (L.oh == INVALID_HANDLE_VALUE) {
            std::fprintf(stderr, "hkv_store: cannot open overlapped %s (err=%lu)\n", path.c_str(),
                         static_cast<unsigned long>(GetLastError()));
            CloseHandle(L.h);
            L.h = INVALID_HANDLE_VALUE;
            return false;
        }
#else
        L.fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (L.fd < 0) {
            std::fprintf(stderr, "hkv_store: cannot open %s\n", path.c_str());
            return false;
        }
#endif
        return true;
    }

    void close_layer_locked(Layer& L) {
        if (!L.attached && L.k_cpu == nullptr) return;
#if defined(_WIN32)
        if (L.h != INVALID_HANDLE_VALUE) CloseHandle(L.h);
        L.h = INVALID_HANDLE_VALUE;
        if (L.oh != INVALID_HANDLE_VALUE) CloseHandle(L.oh);
        L.oh = INVALID_HANDLE_VALUE;
#else
        if (L.fd >= 0) ::close(L.fd);
        L.fd = -1;
#endif
        L.attached = false;
    }

    bool read_page_locked(Layer& L, int64_t b, void* dst) {
        const int64_t off = b * page_bytes_;
#if defined(_WIN32)
        LARGE_INTEGER pos{};
        pos.QuadPart = off;
        if (!SetFilePointerEx(L.h, pos, nullptr, FILE_BEGIN)) return false;
        DWORD got = 0;
        if (!ReadFile(L.h, dst, static_cast<DWORD>(page_bytes_), &got, nullptr) || got != static_cast<DWORD>(page_bytes_))
            return false;
#else
        const ssize_t got = ::pread(L.fd, dst, static_cast<size_t>(page_bytes_), static_cast<off_t>(off));
        if (got != static_cast<ssize_t>(page_bytes_)) return false;
#endif
        return true;
    }

    bool read_range_locked(Layer& L, int64_t b0, int64_t n, void* dst) {
        if (n <= 0) return true;
        const int64_t off = b0 * page_bytes_;
        const size_t bytes = static_cast<size_t>(n) * static_cast<size_t>(page_bytes_);
#if defined(_WIN32)
        LARGE_INTEGER pos{};
        pos.QuadPart = off;
        if (!SetFilePointerEx(L.h, pos, nullptr, FILE_BEGIN)) return false;
        DWORD got = 0;
        return ReadFile(L.h, dst, static_cast<DWORD>(bytes), &got, nullptr) && got == static_cast<DWORD>(bytes);
#else
        return ::pread(L.fd, dst, bytes, static_cast<off_t>(off)) == static_cast<ssize_t>(bytes);
#endif
    }

    bool write_range_locked(Layer& L, int64_t b0, int64_t n, const void* src) {
        if (n <= 0) return true;
        const int64_t off = b0 * page_bytes_;
        const size_t bytes = static_cast<size_t>(n) * static_cast<size_t>(page_bytes_);
#if defined(_WIN32)
        LARGE_INTEGER pos{};
        pos.QuadPart = off;
        if (!SetFilePointerEx(L.h, pos, nullptr, FILE_BEGIN)) return false;
        DWORD done = 0;
        return WriteFile(L.h, src, static_cast<DWORD>(bytes), &done, nullptr) && done == static_cast<DWORD>(bytes);
#else
        return ::pwrite(L.fd, src, bytes, static_cast<off_t>(off)) == static_cast<ssize_t>(bytes);
#endif
    }

    void publish_flushed_locked() {
#if defined(STRATA_HKV_NO_CUDA)
        // flushed_dev_ aliases flushed_h_ directly.
#else
        if (flushed_dev_ != nullptr && !flushed_h_.empty())
            cudaMemcpy(flushed_dev_, flushed_h_.data(), flushed_h_.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
#endif
    }

    void worker_loop() {
        auto last_activity = std::chrono::steady_clock::now();
        while (!stop_.load(std::memory_order_acquire)) {
            bool did = false;
#if defined(_WIN32)
            // Windows: collect every pending request and issue all of its reads as concurrent overlapped I/O, so the
            // 96 copy_kernel blocks waiting on one resolve wave are served in one NVMe queue-depth batch instead of
            // one serial 4 KiB read at a time.
            {
                std::lock_guard<std::mutex> g(mu_);
                int cnt = 0;
                for (int i = 0; i < n_req_; ++i)
                    if (reqs_host_[i].state == 1u) pend_[cnt++] = i;
                if (cnt > 0) {
                    bool ok[kMaxReq];
                    bool waiting[kMaxReq];
                    HANDLE hd[kMaxReq];
                    for (int j = 0; j < cnt; ++j) {
                        const int i = pend_[j];
                        const strata::kernels::KvNvmeReq& r = reqs_host_[i];
                        ok[j] = false;
                        waiting[j] = false;
                        hd[j] = nullptr;
                        if (r.slot < 0 || r.slot >= n_slots_ || r.layer < 0 || r.layer >= n_layers_) continue;
                        Layer& L = layers_[index_of(r.slot, r.layer)];
                        if (!L.attached || L.oh == INVALID_HANDLE_VALUE) continue;
                        OVERLAPPED& ov = ovs_[static_cast<size_t>(j)];
                        std::memset(&ov, 0, sizeof ov);
                        const uint64_t off = static_cast<uint64_t>(r.block) * static_cast<uint64_t>(page_bytes_);
                        ov.Offset = static_cast<DWORD>(off & 0xffffffffu);
                        ov.OffsetHigh = static_cast<DWORD>(off >> 32);
                        ov.hEvent = evs_[static_cast<size_t>(j)];
                        ResetEvent(ov.hEvent);
                        uint8_t* dst = data_host_ + static_cast<size_t>(i) * static_cast<size_t>(page_bytes_);
                        hd[j] = L.oh;
                        const BOOL r0 = ReadFile(L.oh, dst, static_cast<DWORD>(page_bytes_), nullptr, &ov);
                        if (r0) {
                            DWORD got = 0;
                            ok[j] = GetOverlappedResult(L.oh, &ov, &got, FALSE) &&
                                    got == static_cast<DWORD>(page_bytes_);
                        } else if (GetLastError() == ERROR_IO_PENDING) {
                            waiting[j] = true;
                        }
                    }
                    for (int j = 0; j < cnt; ++j) {
                        if (waiting[j]) {
                            WaitForSingleObject(evs_[static_cast<size_t>(j)], INFINITE);
                            DWORD got = 0;
                            ok[j] = GetOverlappedResult(hd[j], &ovs_[static_cast<size_t>(j)], &got, FALSE) &&
                                    got == static_cast<DWORD>(page_bytes_);
                        }
                        if (!ok[j]) {
                            const int i = pend_[j];
                            std::memset(data_host_ + static_cast<size_t>(i) * static_cast<size_t>(page_bytes_), 0,
                                        static_cast<size_t>(page_bytes_));
                        }
                    }
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    for (int j = 0; j < cnt; ++j) reqs_host_[pend_[j]].state = 2u;
                    served_.fetch_add(cnt, std::memory_order_relaxed);
                    did = true;
                }
            }
#else
            for (int i = 0; i < n_req_; ++i) {
                strata::kernels::KvNvmeReq& r = reqs_host_[i];
                if (r.state != 1u) continue;
                const int l = r.layer;
                const int s = r.slot;
                const int64_t b = r.block;
                bool ok = false;
                if (l >= 0 && l < n_layers_ && s >= 0 && s < n_slots_) {
                    std::lock_guard<std::mutex> g(mu_);
                    Layer& L = layers_[index_of(s, l)];
                    if (L.attached)
                        ok = read_page_locked(L, b, data_host_ + static_cast<size_t>(i) * static_cast<size_t>(page_bytes_));
                }
                if (!ok) std::memset(data_host_ + static_cast<size_t>(i) * static_cast<size_t>(page_bytes_), 0,
                                     static_cast<size_t>(page_bytes_));
                std::atomic_thread_fence(std::memory_order_seq_cst);
                r.state = 2u;
                served_.fetch_add(1, std::memory_order_relaxed);
                did = true;
            }
#endif
            if (did) {
                last_activity = std::chrono::steady_clock::now();
                continue;
            }
            // Hot for a short while after the last request (a decode window's resolve waves come back-to-back), then
            // sleep so an idle/prefill server does not burn a core.
            const auto idle_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                     std::chrono::steady_clock::now() - last_activity)
                                     .count();
            if (idle_us < 20000) {
                for (int k = 0; k < 128; ++k) {
#if defined(_MSC_VER) || defined(__x86_64__) || defined(__i386__)
                    _mm_pause();
#endif
                }
            } else {
                static const int idle_sleep_us = [] {
                    const char* e = std::getenv("STRATA_HKV_IDLE_US");
                    return e != nullptr ? std::max(1, std::atoi(e)) : 200;
                }();
                std::this_thread::sleep_for(std::chrono::microseconds(idle_sleep_us));
            }
        }
    }

    std::mutex mu_;
    std::string dir_;
    int n_layers_ = 0;
    int n_slots_ = 0;
    int ring_pages_ = 0;
    int attached_ = 0;
    int page_size_ = 0;
    int64_t codes_ = 0, scales_ = 0, vbytes_ = 0, payload_ = 0;
    int page_bytes_ = 0;
    int n_req_ = 0;
    int64_t slice_pages_ = 0;
    bool has_pending_req_locked() const {
        if (reqs_host_ == nullptr) return false;
        for (int i = 0; i < n_req_; ++i)
            if (reqs_host_[i].state == 1u) return true;
        return false;
    }

    int flush_hw_pages_ = 1152;
    bool flush_each_commit_ = false;
    bool verify_ = false;
    bool device_ready_ = false;
    std::atomic<bool> enabled_{false};
    std::atomic<bool> stop_{false};
    std::vector<Layer> layers_;
    std::vector<strata::kernels::KvNvmeDev> devs_;
    std::vector<int32_t> flushed_h_;
    int32_t* flushed_dev_ = nullptr;
    strata::kernels::KvNvmeReq* reqs_host_ = nullptr;
    strata::kernels::KvNvmeReq* reqs_dev_ = nullptr;
    uint8_t* data_host_ = nullptr;
    uint8_t* data_dev_ = nullptr;
    void* slice_host_ = nullptr;
    void* slice_dev_ = nullptr;
    uint8_t* write_buf_ = nullptr;
    uint8_t* read_buf_ = nullptr;
    uint8_t* verify_buf_ = nullptr;
    static constexpr int kMaxReq = 128;
    int pend_[kMaxReq] = {};
#if defined(_WIN32)
    std::vector<OVERLAPPED> ovs_;
    std::vector<HANDLE> evs_;
#endif
    std::thread worker_;
    std::atomic<int64_t> served_{0}, flush_pages_{0}, stage_pages_{0}, verify_ok_{0}, verify_bad_{0}, io_errors_{0},
        overflow_{0};
    std::atomic<uint64_t> flush_bytes_{0}, stage_bytes_{0};
};

}  // namespace strata::hkv

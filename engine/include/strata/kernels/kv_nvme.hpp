// include/strata/kernels/kv_nvme.hpp - HKV v0.2: the device-visible side of the NVMe-backed KV ring.
//
// A streamed QSA layer's pinned host copy is replaced by a bounded ring (STRATA_HKV_NVME=1, --hkv-nvme DIR):
// completed pages are flushed to the per-layer archive `L<l>_KV.blk` and evicted blocks are refilled from it on a
// miss.  The copy kernel in kv_stream.cu talks to the host store through these two PODs, both carved from
// device-mapped pinned memory so the captured graphs can bake their addresses in:
//   reqs[i].state  0 free -> 1 requested (kernel) -> 2 ready (host worker) -> 0 free (kernel)
//   data          n_req page records of `page_bytes` bytes (codes | scales | V | pad), filled by the worker
//   flushed[layer] the number of completed pages of that layer already written to NVMe; blocks below it are read
//                  from the archive, blocks at or above it still live in the ring.
#pragma once

#include <cstdint>

namespace strata::kernels {

struct KvNvmeReq {
    volatile uint32_t state;   ///< 0 free, 1 requested, 2 ready
    int32_t layer;
    int64_t block;
    int32_t slot;              ///< batch slot (0: the solo/main session, b+1: batch slot b)
    int32_t pad;
};

struct KvNvmeDev {
    KvNvmeReq* reqs = nullptr;         ///< (n_req,) device-mapped pinned request slots
    uint8_t* data = nullptr;           ///< (n_req * page_bytes) device-mapped pinned staging records
    const int32_t* flushed = nullptr;  ///< device pointer to this (slot, layer)'s flushed page count
    int32_t n_req = 0;
    int32_t page_bytes = 0;            ///< 4096-aligned record stride
    int32_t codes = 0;                 ///< K int8 code bytes per page
    int32_t scales = 0;                ///< K fp16 scale bytes per page
    int32_t vbytes = 0;                ///< rotated Q4_0 V bytes per page
    int32_t ring_pages = 0;            ///< pages in the pinned host ring
    int32_t layer = 0;
    int32_t slot = 0;                  ///< batch slot index (see KvNvmeReq::slot)
};

}  // namespace strata::kernels

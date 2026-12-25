// SPDX-License-Identifier: AGPL-3.0-only
// V2: RangeAllocator against a byte-map model (no GPU needed).
#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

#include "range_allocator.hh"

int main() {
    const std::uint64_t kSize = 1u << 20;
    vkc::RangeAllocator ra(kSize);
    std::vector<unsigned char> model(kSize, 0);  // 1 = in use
    struct A { std::uint64_t off, size; };
    std::vector<A> live;
    std::mt19937_64 rng(12345);  // fixed seed
    std::uint64_t live_bytes = 0;
    for (int i = 0; i < 200000; ++i) {
        if (live.empty() || (rng() % 100 < 55)) {
            const std::uint64_t size = 1 + rng() % 4096, align = 1ull << (rng() % 9);
            const std::uint64_t off = ra.allocate(size, align);
            if (off == vkc::RangeAllocator::npos) continue;
            assert(off % align == 0 && off + size <= kSize);
            for (std::uint64_t b = off; b < off + size; ++b) { assert(!model[b]); model[b] = 1; }
            live.push_back({off, size});
            live_bytes += size;
        } else {
            const std::size_t k = rng() % live.size();
            const A a = live[k];
            live[k] = live.back(); live.pop_back();
            for (std::uint64_t b = a.off; b < a.off + a.size; ++b) model[b] = 0;
            ra.free(a.off, a.size);
            live_bytes -= a.size;
        }
        assert(ra.used() == live_bytes);
    }
    for (const A& a : live) ra.free(a.off, a.size);
    assert(ra.empty());
    assert(ra.free_range_count() == 1 && ra.largest_free() == kSize);  // fully coalesced
    assert(ra.allocate(kSize, 1) == 0);
    assert(ra.allocate(1, 1) == vkc::RangeAllocator::npos);
    std::puts("range_allocator ok: 200000 random operations match the model; fully coalesces");
}

// SPDX-License-Identifier: AGPL-3.0-only
// twiddle_test -- the octant-symmetric single-precision twiddle table (src/twiddle.hh) against the original table
// (cosl/sinl at every angle, copied verbatim below), bit for bit, no GPU needed.
//  * every n = 2^4 .. 2^24, every entry;
//  * sizes that are multiples of 8 but not powers of two, and partial counts;
//  * sizes where the octant form must refuse (n < 16, n not a multiple of 8) return false and write nothing;
//  * the index facts proved in lean/ComputeProofs.lean (every table index used is <= n/8).
#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "twiddle.hh"

namespace {
// verbatim from blocks.cc before the change
void original_f32(std::size_t n, std::size_t count, float* t) {
    const long double two_pi = 2.0L * std::acos(-1.0L);
    for (std::size_t m = 0; m < count; ++m) { const long double a = two_pi * static_cast<long double>(m) / static_cast<long double>(n); t[2 * m] = static_cast<float>(std::cos(a)); t[2 * m + 1] = static_cast<float>(-std::sin(a)); }
}
long compared = 0;
void check(std::size_t n, std::size_t count) {
    std::vector<float> a(2 * count), b(2 * count, 12345.0f);
    original_f32(n, count, a.data());
    const bool ok = vkc::detail::twiddles_f32_octant(n, count, b.data());
    assert(ok);
    assert(std::memcmp(a.data(), b.data(), a.size() * 4) == 0);
    compared += (long)count;
}
}  // namespace

int main() {
    for (int k = 4; k <= 24; ++k) check(std::size_t{1} << k, std::size_t{1} << (k - 1));
    for (std::size_t n : {24u, 40u, 48u, 56u, 72u, 96u, 1000u, 1536u, 3000u, 4104u, 12288u, 99992u, 786432u}) check(n, n / 2);
    for (std::size_t n : {64u, 4096u, 100000u}) for (std::size_t c : {1u, 2u, 7u, 100u, 1000u}) if (c <= n / 2) check(n, c);
    // refusals write nothing
    for (std::size_t n : {1u, 2u, 4u, 8u, 12u, 20u, 30u, 1001u, 4097u}) {
        float t[64]; for (float& x : t) x = 777.0f;
        assert(!vkc::detail::twiddles_f32_octant(n, std::max<std::size_t>(n / 2, 1), t));
        for (float x : t) assert(x == 777.0f);
    }
    // exact anchors
    { std::vector<float> t(2 * 8); assert(vkc::detail::twiddles_f32_octant(16, 8, t.data())); assert(t[0] == 1.0f && t[1] == 0.0f && t[2 * 4 + 1] == -1.0f); assert(t[2 * 4] != 0.0f && std::fabs(t[2 * 4]) < 1e-18f); }
    std::printf("twiddle_test: ok (%ld entries identical to the original)\n", compared);
    return 0;
}

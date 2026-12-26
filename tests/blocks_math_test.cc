// SPDX-License-Identifier: AGPL-3.0-only
// blocks_math_test -- the host arithmetic of the L2 blocks (src/blocks_math.hh), no GPU needed.
//  * Convolver geometry against the Lean model (lean/ComputeProofs.lean), and the properties the model proves
//    checked on every m from 1 to 2^20;
//  * fft_steps: the radices multiply to 2^L for every L up to 26;
//  * twiddles: the live tables (sincosl) equal, bit for bit, the tables made with separate cosl and sinl (the
//    code before the change, copied below) for every m of every n = 2^1..2^20 and for odd sizes, in float and
//    double; and they are on the unit circle to rounding.
#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "blocks_math.hh"

namespace {
struct Geom { std::size_t m, n, hop; };
struct Blocks { std::size_t lx, m, blocks; };
#include "blocks_math_vectors.inc"

// The twiddle code exactly as it was before sincosl (verbatim from blocks.cc).
void ref_f32(std::size_t n, std::size_t count, float* t) {
    const long double two_pi = 2.0L * std::acos(-1.0L);
    for (std::size_t m = 0; m < count; ++m) { const long double a = two_pi * static_cast<long double>(m) / static_cast<long double>(n); t[2 * m] = static_cast<float>(std::cos(a)); t[2 * m + 1] = static_cast<float>(-std::sin(a)); }
}
void ref_f64(std::size_t n, std::size_t count, double* t) {
    const long double two_pi = 2.0L * std::acos(-1.0L);
    for (std::size_t m = 0; m < count; ++m) { const long double a = two_pi * static_cast<long double>(m) / static_cast<long double>(n); t[2 * m] = static_cast<double>(std::cos(a)); t[2 * m + 1] = static_cast<double>(-std::sin(a)); }
}
}  // namespace

int main() {
    using namespace vkc::detail;

    // ---- Convolver geometry vs the Lean model -----------------------------------------------------------
    for (const Geom& g : kGeom) {
        const std::size_t n = conv_fft_size(g.m);
        if (g.n == 0) { assert(n > kConvMaxFft); continue; }
        assert(n == g.n && conv_hop(n, g.m) == g.hop);
    }
    for (const Blocks& b : kBlocks) {
        const std::size_t n = conv_fft_size(b.m);
        assert(conv_max_blocks(b.lx, b.m, conv_hop(n, b.m)) == b.blocks);
    }
    // the theorems, on every kernel length the engine accepts
    for (std::size_t m = 1; m <= (std::size_t{1} << 20); ++m) {
        const std::size_t n = conv_fft_size(m);
        assert(n >= 2048 && (n & (n - 1)) == 0);              // power of two (fftSize_form)
        assert(n >= 4 * m && n <= kConvMaxFft);               // fftSize_ge / fftSize_covers
        assert(n == 2048 || n / 2 < 4 * m);                   // fftSize_minimal
        assert(conv_hop(n, m) >= 3 * m + 1);                  // hop_lower_bound
    }
    assert(conv_fft_size((std::size_t{1} << 20) + 1) == (std::size_t{1} << 23));   // fftSize_limit_exact
    for (std::size_t m : {1u, 7u, 1025u, 65536u}) {
        const std::size_t hop = conv_hop(conv_fft_size(m), m);
        for (std::size_t lx = 1; lx <= 40000; lx += 997) {
            const std::size_t b = conv_max_blocks(lx, m, hop);
            assert(b * hop >= lx + m - 1 && b * hop < lx + m - 1 + hop);   // blocks_cover / blocks_tight
        }
    }

    // ---- FFT passes --------------------------------------------------------------------------------------
    for (std::uint32_t L = 0; L <= 26; ++L) {
        const auto v = fft_steps(L);
        std::uint64_t prod = 1; std::uint32_t ns = 1;
        for (const Step& s : v) { assert(s.ns == ns); prod *= s.r4 ? 4 : 2; ns *= s.r4 ? 4 : 2; }
        assert(prod == (std::uint64_t{1} << L) && v.size() == (L + 1) / 2);   // fft_radix_product, fft_pass_count
    }

    // ---- twiddles: live == before, bit for bit -----------------------------------------------------------
    long compared = 0;
    auto same = [&](std::size_t n, std::size_t stride) {
        const std::size_t count = std::max<std::size_t>(n / 2, 1);
        std::vector<float> a(2 * count), b(2 * count);
        std::vector<double> c(2 * count), d(2 * count);
        twiddles_f32(n, count, a.data()); ref_f32(n, count, b.data());
        twiddles_f64(n, count, c.data()); ref_f64(n, count, d.data());
        for (std::size_t m = 0; m < count; m += stride) {
            assert(std::memcmp(&a[2 * m], &b[2 * m], 8) == 0);
            assert(std::memcmp(&c[2 * m], &d[2 * m], 16) == 0);
            ++compared;
        }
    };
    for (int k = 1; k <= 20; ++k) same(std::size_t{1} << k, 1);          // every entry
    for (std::size_t n : {3u, 6u, 100u, 3000u, 12345u, 99991u}) same(n, 1);
    same(std::size_t{1} << 26, 4099);                                      // the largest FFT, sampled
    // unit circle and anchors
    {
        const std::size_t n = std::size_t{1} << 16;
        std::vector<double> t(n);
        twiddles_f64(n, n / 2, t.data());
        double worst = 0;
        for (std::size_t m = 0; m < n / 2; ++m) worst = std::fmax(worst, std::fabs(t[2 * m] * t[2 * m] + t[2 * m + 1] * t[2 * m + 1] - 1.0));
        std::printf("twiddle |w|^2 - 1 <= %.3g (double, n = 2^16)\n", worst);
        assert(worst < 4e-16);
        assert(t[0] == 1.0 && t[1] == 0.0);                       // w^0 = 1 exactly
        std::printf("tw[n/4] = (%.3g, %.3g): re is not exactly 0 (two*pi is rounded)\n", t[2 * (n / 4)], t[2 * (n / 4) + 1]);
        assert(std::fabs(t[2 * (n / 4)]) < 1e-18 && t[2 * (n / 4) + 1] == -1.0);
    }
    std::printf("blocks_math_test: ok (%ld twiddle entries compared, both precisions)\n", compared);
    return 0;
}

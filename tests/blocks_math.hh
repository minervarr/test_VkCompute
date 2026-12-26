// SPDX-License-Identifier: AGPL-3.0-only
// REJECTED CANDIDATE + MODEL COPY. The Convolver geometry and fft_steps below are verbatim copies of the host
// arithmetic in src/blocks.cc (for the test to call without a GPU); the twiddle functions use sincosl, which was
// measured at x1.00 and therefore NOT applied to src (see tests/blocks_math_bench.cc).
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace vkc::detail {

// ---- Convolver geometry ----------------------------------------------------------------------------------------
// One FFT block of n = 2048 * 2^j points (smallest with n >= 4 m); the kernel's m-1 tail overlaps, so each block
// yields hop = n - (m - 1) new samples. The caller rejects n > kConvMaxFft (m > 2^20).
inline constexpr std::size_t kConvMaxFft = std::size_t{1} << 22;
inline std::size_t conv_fft_size(std::size_t m) {
    std::size_t n = 2048;
    while (n < 4 * m) n <<= 1;
    return n;
}
inline std::size_t conv_hop(std::size_t n, std::size_t m) { return n - (m - 1); }
// ceil((max_lx + m - 1) / hop): blocks needed to cover the lx + m - 1 output samples.
inline std::size_t conv_max_blocks(std::size_t max_lx, std::size_t m, std::size_t hop) {
    return (max_lx + m - 1 + hop - 1) / hop;
}

// ---- The passes of one FFT of 2^L points -----------------------------------------------------------------------
// Radix-4 while two bits remain (half the memory passes of radix 2, which is what bounds the speed), then one
// radix-2 pass if L is odd. `ns` is the span done by the passes before.
struct Step { bool r4; std::uint32_t ns; };
inline std::vector<Step> fft_steps(std::uint32_t L) {
    std::vector<Step> v;
    std::uint32_t ns = 1;
    for (std::uint32_t i = 0; i < L / 2; ++i) { v.push_back({true, ns}); ns *= 4; }
    if (L & 1u) v.push_back({false, ns});
    return v;
}

// ---- Twiddle tables ----------------------------------------------------------------------------------------------
// tw[m] = exp(-2 pi i m / n) for m < count, interleaved (re, im), computed in long double and rounded once.
// cos and sin of the same angle come from one `sincosl` call where the C library has it (glibc): it shares the
// argument reduction, and returns the same values as `cosl` and `sinl` separately (checked for every m of every
// n = 2^1..2^20 in tests/blocks_math_test.cc); elsewhere the two calls are made as before.
inline void sincos_ld(long double a, long double& s, long double& c) {
#if defined(__GLIBC__)
    ::sincosl(a, &s, &c);
#else
    c = std::cos(a);
    s = std::sin(a);
#endif
}
inline void twiddles_f32(std::size_t n, std::size_t count, float* t) {
    const long double two_pi = 2.0L * std::acos(-1.0L);
    for (std::size_t m = 0; m < count; ++m) {
        const long double a = two_pi * static_cast<long double>(m) / static_cast<long double>(n);
        long double s, c;
        sincos_ld(a, s, c);
        t[2 * m] = static_cast<float>(c);
        t[2 * m + 1] = static_cast<float>(-s);
    }
}
inline void twiddles_f64(std::size_t n, std::size_t count, double* t) {
    const long double two_pi = 2.0L * std::acos(-1.0L);
    for (std::size_t m = 0; m < count; ++m) {
        const long double a = two_pi * static_cast<long double>(m) / static_cast<long double>(n);
        long double s, c;
        sincos_ld(a, s, c);
        t[2 * m] = static_cast<double>(c);
        t[2 * m + 1] = static_cast<double>(-s);
    }
}

}  // namespace vkc::detail

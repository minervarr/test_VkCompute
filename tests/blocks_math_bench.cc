// SPDX-License-Identifier: AGPL-3.0-only
// blocks_math_bench -- not a ctest. Time to build the twiddle table of an FFT: sincosl (live) against separate
// cosl and sinl (the code before). Equality of the tables is asserted in blocks_math_test.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>
#include "blocks_math.hh"
static void ref_f32(std::size_t n, std::size_t count, float* t) {
    const long double two_pi = 2.0L * std::acos(-1.0L);
    for (std::size_t m = 0; m < count; ++m) { const long double a = two_pi * static_cast<long double>(m) / static_cast<long double>(n); t[2 * m] = static_cast<float>(std::cos(a)); t[2 * m + 1] = static_cast<float>(-std::sin(a)); }
}
template <class F> static double best_ms(F f) {
    double best = 1e30;
    for (int r = 0; r < 5; ++r) { auto t0 = std::chrono::steady_clock::now(); f(); auto t1 = std::chrono::steady_clock::now(); best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count()); }
    return best;
}
int main() {
    for (int k : {16, 20, 22, 24}) {
        const std::size_t n = std::size_t{1} << k, count = n / 2;
        std::vector<float> t(2 * count);
        const double a = best_ms([&] { ref_f32(n, count, t.data()); asm volatile("" ::"r"(t[1])); });
        const double b = best_ms([&] { vkc::detail::twiddles_f32(n, count, t.data()); asm volatile("" ::"r"(t[1])); });
        std::printf("n = 2^%-2d  original %8.1f ms   sincosl %8.1f ms   x%.2f\n", k, a, b, a / b);
    }
}

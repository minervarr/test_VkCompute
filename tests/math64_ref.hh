// SPDX-License-Identifier: AGPL-3.0-only
// CPU mirror of shaders/include/vkc/math64.glsl and random.glsl: the SAME sequence of IEEE operations, so a
// device with exactly rounded add, mul and fma must return identical bits. Compiled with -ffp-contract=off.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

#include "math64_consts.hh"

namespace vkc::ref {

struct DD { double hi, lo; };

inline DD two_sum(double a, double b) { double s = a + b, bb = s - a, t1 = s - bb, t2 = a - t1, t3 = b - bb; return {s, t2 + t3}; }
inline DD fast_two_sum(double a, double b) { double s = a + b, t = s - a; return {s, b - t}; }
inline DD two_prod(double a, double b) { double p = a * b; return {p, std::fma(a, b, -p)}; }
inline DD dd_add(DD a, DD b) {
    DD s = two_sum(a.hi, b.hi), t = two_sum(a.lo, b.lo);
    double c = s.lo + t.hi;
    DD u = fast_two_sum(s.hi, c);
    double d = t.lo + u.lo;
    return fast_two_sum(u.hi, d);
}
inline DD dd_mul(DD a, DD b) {
    DD p = two_prod(a.hi, b.hi);
    double c1 = a.lo * b.hi, c2 = std::fma(a.hi, b.lo, c1), c3 = p.lo + c2;
    return fast_two_sum(p.hi, c3);
}

inline std::uint64_t bits_of(double d) { std::uint64_t b; std::memcpy(&b, &d, 8); return b; }
inline double from_bits(std::uint64_t b) { double d; std::memcpy(&d, &b, 8); return d; }

inline double recip(double d) {
    double a = std::fabs(d), y = from_bits(0x7FDE623822FC16E6ull - bits_of(a));
    for (int i = 0; i < 4; ++i) { double e = std::fma(-a, y, 1.0); y = std::fma(y, e, y); }
    return d < 0.0 ? -y : y;
}
inline double div(double a, double b) { double y = recip(b), q = a * y, r = std::fma(-b, q, a); return std::fma(r, y, q); }
inline double sqrt_(double a) {
    double y = from_bits(0x5FE6EB50C7B537A9ull - (bits_of(a) >> 1)), ha = 0.5 * a;
    for (int i = 0; i < 5; ++i) { double yy = y * y, e = std::fma(-ha, yy, 0.5); y = std::fma(y, e, y); }
    double s = a * y, r = std::fma(-s, s, a), hy = 0.5 * y;
    return std::fma(r, hy, s);
}

inline void sincos_turns(std::uint64_t phase, double& s, double& c) {
    unsigned q = static_cast<unsigned>(phase >> 62);
    std::uint64_t f = phase & 0x3FFFFFFFFFFFFFFFull;
    bool swap = f >= 0x2000000000000000ull;
    std::uint64_t g = swap ? (0x4000000000000000ull - f) : f;
    double g_hi = static_cast<double>((g >> 31) << 31), g_lo = static_cast<double>(g & 0x7FFFFFFFull);
    double p = g_hi * PI_2_62_HI, e = std::fma(g_hi, PI_2_62_HI, -p), t1 = g_hi * PI_2_62_LO, t2 = std::fma(g_lo, PI_2_62_HI, t1);
    double lo = e + t2, xh = p + lo, dxh = xh - p, xl = lo - dxh, z = xh * xh;
    double ps = VKC_SIN_C[7];
    for (int i = 6; i >= 0; --i) ps = std::fma(ps, z, VKC_SIN_C[i]);
    double xz = xh * z, sx = std::fma(xz, ps, xh);
    double pc = VKC_COS_C[6];
    for (int i = 5; i >= 0; --i) pc = std::fma(pc, z, VKC_COS_C[i]);
    double cx = std::fma(z, std::fma(z, pc, -0.5), 1.0);
    double s0 = std::fma(xl, cx, sx), c0 = std::fma(-xl, sx, cx);
    if (swap) { double t = s0; s0 = c0; c0 = t; }
    if (q == 0) { s = s0; c = c0; } else if (q == 1) { s = c0; c = -s0; } else if (q == 2) { s = -s0; c = -c0; } else { s = -c0; c = s0; }
}

inline double pow2(int k) { return from_bits(static_cast<std::uint64_t>(k + 1023) << 52); }

inline double exp_(double x) {
    if (!(x > -745.0)) return 0.0;
    if (x > 709.78) return from_bits(0x7FF0000000000000ull);
    double xi = x * INV_LN2, kf = std::nearbyint(xi);
    double r = std::fma(-kf, LN2_HI, x);
    r = std::fma(-kf, LN2_LO, r);
    double p = VKC_EXP_C[11];
    for (int i = 10; i >= 0; --i) p = std::fma(p, r, VKC_EXP_C[i]);
    double er = std::fma(r, std::fma(r, p, 1.0), 1.0);
    int k = static_cast<int>(kf), k1 = k / 2, k2 = k - k1;
    double v1 = er * pow2(k1);
    return v1 * pow2(k2);
}

inline double log_(double x) {
    std::uint64_t b = bits_of(x);
    int e = static_cast<int>((b >> 52) & 0x7FF) - 1023;
    double m = from_bits((b & 0x000FFFFFFFFFFFFFull) | 0x3FF0000000000000ull);
    if (m > 1.4142135623730951) { m = m * 0.5; e += 1; }
    double f = m - 1.0, den = 2.0 + f, s = div(f, den), z = s * s;
    double p = VKC_LOG_C[9];
    for (int i = 8; i >= 0; --i) p = std::fma(p, z, VKC_LOG_C[i]);
    double s2 = 2.0 * s, t = s2 * z, l = std::fma(t, p, s2), ed = static_cast<double>(e);
    return std::fma(ed, LN2_HI, std::fma(ed, LN2_LO, l));
}

inline std::uint64_t mix64(std::uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
inline std::uint64_t random_u64(std::uint64_t key, std::uint64_t counter) { return mix64(key + counter * 0x9E3779B97F4A7C15ull); }

inline void gauss2(std::uint64_t key, std::uint64_t counter, double& g0, double& g1) {
    double u = (static_cast<double>(random_u64(key, 2 * counter) >> 11) + 0.5) * 1.1102230246251565e-16;
    std::uint64_t phase = random_u64(key, 2 * counter + 1);
    double radius = sqrt_(-2.0 * log_(u)), s, c;
    sincos_turns(phase, s, c);
    g0 = radius * c;
    g1 = radius * s;
}

}  // namespace vkc::ref

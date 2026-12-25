// SPDX-License-Identifier: AGPL-3.0-only
// V8: FFT (2^n up to 2^24, f32 and f64, batched, forward+inverse) against a long double reference, and the
// overlap-save convolution against the direct sum. The reference FFT is itself checked against a naive DFT.
#undef NDEBUG
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdio>
#include <random>

#include "vkc/blocks.hh"
#include "vkc/context.hh"

namespace {
using namespace vkc;
using blocks::FftPrecision;
using LC = std::complex<long double>;

void ref_fft(std::vector<LC>& a, bool inv) {  // iterative radix-2 in long double
    const std::size_t n = a.size();
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (std::size_t len = 2; len <= n; len <<= 1) {
        const long double ang = 2.0L * std::acos(-1.0L) / static_cast<long double>(len) * (inv ? 1 : -1);
        // Twiddles of this stage are computed once (len/2 sin/cos pairs), not once per block: the
        // reference was dominated by long double sin/cos calls (minutes in a Debug build at 2^24).
        std::vector<LC> w(len / 2);
        for (std::size_t k = 0; k < len / 2; ++k) w[k] = LC(std::cos(ang * k), std::sin(ang * k));
        for (std::size_t i = 0; i < n; i += len)
            for (std::size_t k = 0; k < len / 2; ++k) {
                const LC u = a[i + k], v = a[i + k + len / 2] * w[k];
                a[i + k] = u + v; a[i + k + len / 2] = u - v;
            }
    }
    if (inv) for (auto& x : a) x /= static_cast<long double>(n);
}

std::unique_ptr<Buffer> buf(Device& dev, std::size_t bytes) {
    BufferDesc d; d.size = std::max<std::size_t>(bytes, 16);
    auto b = dev.create_buffer(d); assert(b.ok()); return std::move(b.value());
}

template <class R>
double rel_err(const std::vector<R>& got, const std::vector<LC>& want, std::size_t off) {
    long double num = 0, den = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
        const long double dr = got[2 * (off + i)] - want[i].real(), di = got[2 * (off + i) + 1] - want[i].imag();
        num += dr * dr + di * di; den += std::norm(want[i]);
    }
    return static_cast<double>(std::sqrt(num / den));
}

template <class R>
void fft_case(Device& dev, std::mt19937_64& rng, std::size_t n, std::size_t batch, FftPrecision prec) {
    const double eps = sizeof(R) == 4 ? 5.96e-8 : 1.11e-16;
    const std::size_t total = n * batch;
    std::uniform_real_distribution<double> u(-1, 1);
    std::vector<R> x(2 * total), y(2 * total);
    for (auto& v : x) v = static_cast<R>(u(rng));
    auto in = buf(dev, total * 2 * sizeof(R)), out = buf(dev, total * 2 * sizeof(R)), back = buf(dev, total * 2 * sizeof(R));
    assert(dev.upload(*in, x.data(), x.size() * sizeof(R)).ok());
    auto f = blocks::Fft::create(dev, prec, n, batch, *in, *out, false);
    auto g = blocks::Fft::create(dev, prec, n, batch, *out, *back, true);
    assert(f.ok() && g.ok());
    assert(f.value()->run().ok());
    assert(dev.download(*out, y.data(), y.size() * sizeof(R)).ok());
    double worst = 0;
    const std::size_t check = std::min<std::size_t>(batch, 3);
    for (std::size_t b = 0; b < check; ++b) {
        const std::size_t bi = b == 0 ? 0 : (b == 1 ? batch / 2 : batch - 1);
        std::vector<LC> r(n);
        for (std::size_t i = 0; i < n; ++i) r[i] = LC(x[2 * (bi * n + i)], x[2 * (bi * n + i) + 1]);
        ref_fft(r, false);
        worst = std::max(worst, rel_err(y, r, bi * n));
    }
    assert(g.value()->run().ok());
    std::vector<R> z(2 * total);
    assert(dev.download(*back, z.data(), z.size() * sizeof(R)).ok());
    long double num = 0, den = 0;
    for (std::size_t i = 0; i < 2 * total; ++i) { const long double d = z[i] - x[i]; num += d * d; den += static_cast<long double>(x[i]) * x[i]; }
    const double rt = static_cast<double>(std::sqrt(num / den));
    const double bound = 2.0 * std::max(1.0, std::log2(static_cast<double>(n))) * eps;
    std::printf("    %s n=2^%-2d batch=%-6zu forward err %.3g (bound %.3g, %.2f of it)  round trip %.3g\n", sizeof(R) == 4 ? "f32" : "f64",
                static_cast<int>(std::log2(static_cast<double>(n))), batch, worst, bound, worst / bound, rt);
    assert(worst <= bound && rt <= 2 * bound);
}

void ref_vs_naive() {
    std::mt19937_64 rng(5);
    for (std::size_t n : {1u, 2u, 8u, 64u, 256u}) {
        std::vector<LC> a(n), b;
        for (auto& v : a) v = LC(static_cast<double>(rng() % 1000) / 500 - 1, static_cast<double>(rng() % 1000) / 500 - 1);
        b = a; ref_fft(b, false);
        for (std::size_t k = 0; k < n; ++k) {
            LC s = 0;
            for (std::size_t j = 0; j < n; ++j) { const long double an = -2.0L * std::acos(-1.0L) * static_cast<long double>(j * k % n) / static_cast<long double>(n); s += a[j] * LC(std::cos(an), std::sin(an)); }
            assert(std::abs(s - b[k]) < 1e-15L * (1 + n));
        }
    }
    std::puts("    reference FFT equals the naive DFT (n = 1..256)");
}

template <class R>
void conv_case(Device& dev, std::mt19937_64& rng, std::size_t lx, std::size_t m, FftPrecision prec) {
    std::uniform_real_distribution<double> u(-1, 1);
    std::vector<R> x(lx), h(m), y(lx + m - 1);
    for (auto& v : x) v = static_cast<R>(u(rng));
    for (auto& v : h) v = static_cast<R>(u(rng));
    auto bx = buf(dev, lx * sizeof(R)), bh = buf(dev, m * sizeof(R)), by = buf(dev, (lx + m - 1) * sizeof(R));
    assert(dev.upload(*bx, x.data(), lx * sizeof(R)).ok() && dev.upload(*bh, h.data(), m * sizeof(R)).ok());
    auto c = blocks::Convolver::create(dev, prec, *bh, m, *bx, *by, lx);
    assert(c.ok());
    assert(c.value()->run(lx).ok());
    assert(dev.download(*by, y.data(), y.size() * sizeof(R)).ok());
    long double num = 0, den = 0;
    const std::size_t step = std::max<std::size_t>(1, y.size() / 4000);  // direct sum on a spread of outputs
    for (std::size_t o = 0; o < y.size(); o += (o < 64 || o + 64 > y.size()) ? 1 : step) {
        long double s = 0;
        const std::size_t j0 = o >= lx ? o - lx + 1 : 0, j1 = std::min(m - 1, o);
        for (std::size_t j = j0; j <= j1; ++j) s += static_cast<long double>(h[j]) * x[o - j];
        const long double d = y[o] - s; num += d * d; den += s * s;
    }
    const double e = static_cast<double>(std::sqrt(num / den)), eps = sizeof(R) == 4 ? 5.96e-8 : 1.11e-16;
    std::printf("    %s conv lx=%-8zu taps=%-6zu (FFT %zu) error vs direct sum %.3g\n", sizeof(R) == 4 ? "f32" : "f64", lx, m, c.value()->fft_size(), e);
    assert(e <= 3 * std::log2(static_cast<double>(c.value()->fft_size())) * eps);
}
}  // namespace

int main() {
    auto ctx = Context::create();
    if (!ctx) { std::puts("fft test SKIPPED"); return 0; }
    ref_vs_naive();
    std::mt19937_64 rng(9);
    for (const auto& cap : ctx.value()->enumerate()) {
        DeviceRequirements req; req.force_index = static_cast<int>(cap.index); req.cache_dir = "-";
        auto dev = ctx.value()->create_device(req);
        if (!dev.ok()) { std::printf("  %s: SKIPPED\n", cap.name.c_str()); continue; }
        Device& d = *dev.value();
        std::printf("  %s\n", cap.name.c_str());
        for (std::size_t n : {1u, 2u, 4u, 1024u, 4096u, 1u << 16, 1u << 20, 1u << 24}) fft_case<float>(d, rng, n, n >= (1u << 20) ? 1 : 8, FftPrecision::F32);
        fft_case<float>(d, rng, 1024, 5000, FftPrecision::F32);
        conv_case<float>(d, rng, 100000, 1, FftPrecision::F32);
        conv_case<float>(d, rng, 3, 1000, FftPrecision::F32);
        conv_case<float>(d, rng, 1000000, 4097, FftPrecision::F32);
        if (cap.fp64) {
            for (std::size_t n : {1u, 2u, 1024u, 1u << 16, 1u << 20, 1u << 24}) fft_case<double>(d, rng, n, n >= (1u << 20) ? 1 : 8, FftPrecision::F64);
            fft_case<double>(d, rng, 512, 3000, FftPrecision::F64);
            conv_case<double>(d, rng, 1000000, 4097, FftPrecision::F64);
            conv_case<double>(d, rng, 50000, 100000, FftPrecision::F64);
        } else std::puts("    no fp64: double FFT not available (advisory no_fp64)");
    }
    std::puts("fft ok");
}

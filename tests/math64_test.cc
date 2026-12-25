// SPDX-License-Identifier: AGPL-3.0-only
// V6: math64 (sincos on phase in turns, exp, log, div, sqrt, double-double), int128 and random.
//  - integer/random kernel: bit-identical to the CPU on EVERY device (both GPUs here);
//  - fp64 kernel: bit-identical to the CPU mirror of the same algorithm, and error measured against long double.
#undef NDEBUG
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>

#include "math64_ref.hh"
#include "vkc/context.hh"
#include "vkc/embedded.hh"
#include "vkc/version.hh"

namespace {

std::unique_ptr<vkc::Kernel> make_kernel(vkc::Device& dev, const char* name, vkc::Spirv code, std::uint32_t buffers, bool fp64) {
    vkc::KernelSet s{name, {}};
    vkc::KernelVariant v;
    v.name = "v"; v.code = code; v.storage_buffers = buffers; v.push_constant_bytes = 16; v.needs.int64 = true; v.needs.fp64 = fp64;
    s.variants.push_back(v);
    auto k = dev.create_kernel(s);
    assert(k.ok());
    return std::move(k.value());
}

template <class T>
std::unique_ptr<vkc::Buffer> upload(vkc::Device& dev, const std::vector<T>& v) {
    auto b = dev.create_buffer({v.size() * sizeof(T)});
    assert(b.ok());
    assert(dev.upload(*b.value(), v.data(), v.size() * sizeof(T)).ok());
    return std::move(b.value());
}

double ulp_error(double got, long double want) {
    if (want == 0.0L) return got == 0.0 ? 0.0 : INFINITY;
    int e;
    std::frexp(static_cast<double>(want), &e);
    return static_cast<double>(std::fabs(static_cast<long double>(got) - want) / std::ldexp(1.0L, e - 53));
}

struct Push { std::uint32_t count, pad; std::uint64_t key; };

constexpr std::uint32_t N = 1u << 18;

// ---- integers: identical on every device ------------------------------------------------------------
std::vector<std::uint64_t> run_int(vkc::Device& dev, const std::vector<std::uint64_t>& A, const std::vector<std::uint64_t>& B, std::uint64_t key) {
    auto k = make_kernel(dev, "test_int64", vkc::embedded::test_int64(), 3, false);
    auto ba = upload(dev, A), bb = upload(dev, B);
    auto bo = dev.create_buffer({12ull * N * 8});
    assert(bo.ok());
    Push p{N, 0, key};
    assert(dev.run(*k, {N / 64, 1, 1}, {ba.get(), bb.get(), bo.value().get()}, &p, sizeof p).ok());
    std::vector<std::uint64_t> out(12ull * N);
    assert(dev.download(*bo.value(), out.data(), out.size() * 8).ok());
    return out;
}

void check_uniform(const std::vector<std::uint64_t>& out) {  // chi-square of the top 4 bits of the random stream, 15 degrees of freedom
    double bins[16] = {};
    for (std::uint32_t i = 0; i < N; ++i) ++bins[out[12ull * i + 6] >> 60];
    double chi = 0;
    for (double b : bins) chi += (b - N / 16.0) * (b - N / 16.0) / (N / 16.0);
    std::printf("    random uniformity: chi-square %.2f (15 d.o.f., limit 50)\n", chi);
    assert(chi < 50.0);
}

void check_int(const std::vector<std::uint64_t>& A, const std::vector<std::uint64_t>& B, std::uint64_t key, const std::vector<std::uint64_t>& out) {
    __extension__ typedef unsigned __int128 u128;
    for (std::uint32_t i = 0; i < N; ++i) {
        const std::uint64_t* o = &out[12ull * i];
        const u128 m = static_cast<u128>(A[i]) * B[i];
        assert(o[0] == static_cast<std::uint64_t>(m) && o[1] == static_cast<std::uint64_t>(m >> 64));
        const u128 u = (static_cast<u128>(B[i]) << 64) | A[i], w = (static_cast<u128>(A[i]) << 64) | B[i];
        const u128 ad = u + w, sb = u - w;
        assert(o[2] == static_cast<std::uint64_t>(ad) && o[3] == static_cast<std::uint64_t>(ad >> 64));
        assert(o[4] == static_cast<std::uint64_t>(sb) && o[5] == static_cast<std::uint64_t>(sb >> 64));
        assert(o[6] == vkc::ref::random_u64(key, i));
        const u128 sl = u << (A[i] & 127), sr = u >> (B[i] & 127);
        assert(o[7] == static_cast<std::uint64_t>(sl) && o[8] == static_cast<std::uint64_t>(sl >> 64));
        assert(o[9] == static_cast<std::uint64_t>(sr) && o[10] == static_cast<std::uint64_t>(sr >> 64));
        assert(o[11] == vkc::ref::random_u64(~key, i));
    }
}

// ---- doubles ------------------------------------------------------------------------------------------
void run_fp64(vkc::Device& dev, std::mt19937_64& rng, const std::vector<std::uint64_t>& A, const char* name) {
    std::vector<double> X(N), Y(N);
    for (std::uint32_t i = 0; i < N; ++i) {
        X[i] = (static_cast<double>(rng() >> 11) / 9007199254740992.0 * 2.0 - 1.0) * 700.0;                    // exp domain
        Y[i] = std::ldexp(1.0 + static_cast<double>(rng() >> 11) / 9007199254740992.0, static_cast<int>(rng() % 600) - 300);  // log domain
    }
    for (int i = 0; i < 64; ++i) { X[i] = i - 32; Y[i] = 1.0 + (i - 32) * 1e-9; }                              // near 0 and near 1
    Y[64] = 1.0; Y[65] = 2.0; Y[66] = 0.5; Y[67] = 1.4142135623730951; Y[68] = 10.0;
    auto k = make_kernel(dev, "test_math64", vkc::embedded::test_math64(), 4, true);
    auto ba = upload(dev, A), bx = upload(dev, X), by = upload(dev, Y);
    auto bo = dev.create_buffer({12ull * N * 8});
    assert(bo.ok());
    const std::uint64_t key = 0x1234ABCD5678EF01ull;
    Push p{N, 0, key};
    assert(dev.run(*k, {N / 64, 1, 1}, {ba.get(), bx.get(), by.get(), bo.value().get()}, &p, sizeof p).ok());
    std::vector<double> out(12ull * N);
    assert(dev.download(*bo.value(), out.data(), out.size() * 8).ok());

    double max_sin = 0, max_cos = 0, max_exp = 0, max_log = 0, max_div = 0, max_sqrt = 0, max_ddadd = 0, max_ddmul = 0;
    double gsum = 0, gsq = 0, gpairs = 0;
    std::uint64_t diff_bits = 0;
    const long double kPiHalf = std::acos(-1.0L) / 2.0L;
    for (std::uint32_t i = 0; i < N; ++i) {
        const double* o = &out[12ull * i];
        // bit-exact mirror
        double s, c, g0, g1;
        vkc::ref::sincos_turns(A[i], s, c);
        vkc::ref::gauss2(key, i, g0, g1);
        const double mirror[12] = {s, c, vkc::ref::exp_(X[i]), vkc::ref::log_(Y[i]), g0, g1, 0, 0, 0, 0, vkc::ref::div(X[i] == 0 ? 1.0 : X[i], Y[i]), vkc::ref::sqrt_(Y[i])};
        const vkc::ref::DD da = vkc::ref::two_sum(X[i], Y[i] * 1.0e-20), db = vkc::ref::two_sum(Y[i], X[i] * 1.0e-20);
        const vkc::ref::DD sum = vkc::ref::dd_add(da, db), prod = vkc::ref::dd_mul(da, db);
        const double want[12] = {mirror[0], mirror[1], mirror[2], mirror[3], mirror[4], mirror[5], sum.hi, sum.lo, prod.hi, prod.lo, mirror[10], mirror[11]};
        for (int j = 0; j < 12; ++j) {
            if (j == 10 && X[i] == 0) continue;  // the GPU divides 0/Y: mirror divides 1/Y, skip the comparison for that single case
            if (vkc::ref::bits_of(o[j]) != vkc::ref::bits_of(want[j])) ++diff_bits;
        }
        // accuracy against long double
        {
            const std::uint64_t f = A[i] & 0x3FFFFFFFFFFFFFFFull;
            const bool swap = f >= 0x2000000000000000ull;
            const std::uint64_t g = swap ? 0x4000000000000000ull - f : f;
            const long double x = static_cast<long double>(g) * std::ldexp(kPiHalf, -62);
            long double s0 = std::sin(x), c0 = std::cos(x);
            if (swap) std::swap(s0, c0);
            long double rs, rc;
            switch (A[i] >> 62) { case 0: rs = s0; rc = c0; break; case 1: rs = c0; rc = -s0; break; case 2: rs = -s0; rc = -c0; break; default: rs = -c0; rc = s0; }
            max_sin = std::max(max_sin, ulp_error(o[0], rs));
            max_cos = std::max(max_cos, ulp_error(o[1], rc));
        }
        max_exp = std::max(max_exp, ulp_error(o[2], std::exp(static_cast<long double>(X[i]))));
        max_log = std::max(max_log, ulp_error(o[3], std::log(static_cast<long double>(Y[i]))));
        if (X[i] != 0) max_div = std::max(max_div, ulp_error(o[10], static_cast<long double>(X[i]) / static_cast<long double>(Y[i])));
        max_sqrt = std::max(max_sqrt, ulp_error(o[11], std::sqrt(static_cast<long double>(Y[i]))));
        {
            const __float128 qa = static_cast<__float128>(da.hi) + da.lo, qb = static_cast<__float128>(db.hi) + db.lo;
            const __float128 rs = qa + qb, rp = qa * qb;
            const __float128 gs = static_cast<__float128>(o[6]) + o[7], gp = static_cast<__float128>(o[8]) + o[9];
            auto rel = [](__float128 g, __float128 r) { __float128 d = g - r; if (d < 0) d = -d; __float128 a = r < 0 ? -r : r; return a == 0 ? 0.0 : static_cast<double>(d / a); };
            // addition may cancel: its error is relative to the operands' magnitude, not to the (possibly tiny) result
            const __float128 mag = (qa < 0 ? -qa : qa) + (qb < 0 ? -qb : qb);
            max_ddadd = std::max(max_ddadd, rel(gs - rs + mag, mag));
            max_ddmul = std::max(max_ddmul, rel(gp, rp));
        }
        gsum += o[4] + o[5]; gsq += o[4] * o[4] + o[5] * o[5]; gpairs += 2;
    }
    const double gmean = gsum / gpairs, gvar = gsq / gpairs - gmean * gmean;
    std::printf("    %s: bit-exact vs CPU mirror: %llu differing words of %u\n", name, static_cast<unsigned long long>(diff_bits), 12u * N);
    std::printf("    max error (ulp vs long double): sin %.3f cos %.3f exp %.3f log %.3f div %.3f sqrt %.3f; double-double relative: add %.3g mul %.3g (2^-%.0f, 2^-%.0f)\n",
                max_sin, max_cos, max_exp, max_log, max_div, max_sqrt, max_ddadd, max_ddmul, -std::log2(std::max(max_ddadd, 1e-300)), -std::log2(std::max(max_ddmul, 1e-300)));
    std::printf("    gaussian over %.0f samples: mean %.5f variance %.5f\n", gpairs, gmean, gvar);
    assert(diff_bits == 0);
    assert(max_sin <= 1.5 && max_cos <= 1.5 && max_exp <= 2.0 && max_log <= 2.5 && max_div <= 1.0 && max_sqrt <= 1.0);
    assert(max_ddadd < 1e-30 && max_ddmul < 1e-30);
    assert(std::fabs(gmean) < 0.01 && std::fabs(gvar - 1.0) < 0.02);
}

}  // namespace

int main() {
    auto ctx = vkc::Context::create();
    if (!ctx || !vkc::has_embedded_kernels()) { std::puts("math64 test SKIPPED"); return 0; }
    std::mt19937_64 rng(2026);
    std::vector<std::uint64_t> A(N), B(N);
    for (auto& v : A) v = rng();
    for (auto& v : B) v = rng();
    A[0] = 0; A[1] = 1; A[2] = ~0ull; A[3] = 1ull << 62; A[4] = 1ull << 63; A[5] = (1ull << 62) - 1; A[6] = (1ull << 61); A[7] = 3ull << 62;
    for (int i = 8; i < 40; ++i) A[i] = (1ull << (i + 24)) + rng() % 5;   // tiny and edge phases
    const std::uint64_t key = 0xDEADBEEFCAFEF00Dull;
    std::vector<std::uint64_t> first_int;
    for (const auto& cap : ctx.value()->enumerate()) {
        vkc::DeviceRequirements req;
        req.force_index = static_cast<int>(cap.index);
        req.cache_dir = "-";
        req.need_timeline_semaphore = false;
        auto dev = ctx.value()->create_device(req);
        assert(dev.ok());
        std::printf("  %s\n", cap.name.c_str());
        if (!cap.int64) { std::puts("    no int64: skipped"); continue; }
        auto out = run_int(*dev.value(), A, B, key);
        check_int(A, B, key, out);
        check_uniform(out);
        if (first_int.empty()) first_int = out;
        else assert(first_int == out);  // the two devices give the very same bits
        std::puts("    int128 and random: bit-exact vs CPU (__int128 and SplitMix64); identical to the other device");
        if (cap.fp64) run_fp64(*dev.value(), rng, A, cap.name.c_str());
        else std::puts("    no fp64: the double-precision library cannot run here (documented limit, advisory no_fp64)");
    }
    std::puts("math64 ok");
}

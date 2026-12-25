// SPDX-License-Identifier: AGPL-3.0-only
// V7: scan, reduce, histogram against sequential CPU oracles; affine 2x2 scan in double precision; repetition
// to expose race conditions (the scan has a fixed association, so every repetition must give identical bits).
#undef NDEBUG
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <random>

#include "vkc/blocks.hh"
#include "vkc/context.hh"
#include "vkc/version.hh"

namespace {

using namespace vkc;
using blocks::ScanKind;

struct Aff { double a00, a01, a10, a11, b0, b1; };
struct LAff { long double a00, a01, a10, a11, b0, b1; };

template <class A, class F>
A compose(const A& a, const A& b) {  // "a then b", same formulas as the shader
    A r;
    r.a00 = F(b.a00) * a.a00 + b.a01 * a.a10;
    r.a01 = b.a00 * a.a01 + b.a01 * a.a11;
    r.a10 = b.a10 * a.a00 + b.a11 * a.a10;
    r.a11 = b.a10 * a.a01 + b.a11 * a.a11;
    r.b0 = b.a00 * a.b0 + b.a01 * a.b1 + b.b0;
    r.b1 = b.a10 * a.b0 + b.a11 * a.b1 + b.b1;
    return r;
}

std::unique_ptr<Buffer> buf(Device& dev, std::size_t bytes) {
    BufferDesc d;
    d.size = std::max<std::size_t>(bytes, 16);
    auto b = dev.create_buffer(d);
    assert(b.ok());
    return std::move(b.value());
}

std::uint64_t fnv(const void* p, std::size_t n) {
    std::uint64_t h = 1469598103934665603ull;
    for (std::size_t i = 0; i < n; ++i) { h ^= static_cast<const unsigned char*>(p)[i]; h *= 1099511628211ull; }
    return h;
}

void integer_blocks(Device& dev, std::mt19937_64& rng) {
    const std::size_t sizes[] = {1, 2, 255, 256, 257, 2047, 2048, 2049, 4096, 65536 + 13, (1u << 20), (1u << 24) + 37};
    const std::size_t max_n = (1u << 24) + 37;
    auto in = buf(dev, max_n * 4), out = buf(dev, max_n * 4), cnt = buf(dev, 4096 * 4);
    std::vector<std::uint32_t> data(max_n), want(max_n), got(max_n);
    for (auto& v : data) v = static_cast<std::uint32_t>(rng());
    assert(dev.upload(*in, data.data(), max_n * 4).ok());
    auto scan = blocks::Scan::create(dev, ScanKind::SumU32, *in, *out, max_n);
    auto red = blocks::Reduce::create(dev, ScanKind::SumU32, *in, max_n);
    assert(scan.ok() && red.ok());
    for (std::size_t n : sizes) {
        std::uint32_t acc = 0;
        for (std::size_t i = 0; i < n; ++i) { acc += data[i]; want[i] = acc; }
        assert(scan.value()->run(n).ok());
        assert(dev.download(*out, got.data(), n * 4).ok());
        assert(std::equal(want.begin(), want.begin() + static_cast<std::ptrdiff_t>(n), got.begin()));
        std::uint32_t total = 0;
        assert(red.value()->run(n, &total).ok());
        assert(total == acc);
    }
    assert(!scan.value()->run(0).ok() && !scan.value()->run(max_n + 1).ok());
    // in place
    auto inplace = blocks::Scan::create(dev, ScanKind::SumU32, *in, *in, 100000);
    assert(inplace.ok());
    assert(inplace.value()->run(100000).ok());
    std::vector<std::uint32_t> got2(100000);
    assert(dev.download(*in, got2.data(), 400000).ok());
    assert(std::equal(want.begin(), want.begin() + 0, got2.begin()));
    { std::uint32_t acc = 0; for (std::size_t i = 0; i < 100000; ++i) { acc += data[i]; assert(got2[i] == acc); } }
    assert(dev.upload(*in, data.data(), max_n * 4).ok());  // restore the input

    // histograms
    for (auto [bins, shift] : {std::pair<std::uint32_t, std::uint32_t>{256, 0}, {16, 4}, {4096, 7}, {2, 31}}) {
        auto h = blocks::Histogram::create(dev, *in, *cnt, max_n, bins);
        assert(h.ok());
        for (std::size_t n : {std::size_t{1}, std::size_t{4095}, std::size_t{4096}, std::size_t{4097}, std::size_t{1u << 20}, max_n}) {
            std::vector<std::uint32_t> wh(bins, 0), gh(bins);
            for (std::size_t i = 0; i < n; ++i) ++wh[(data[i] >> shift) & (bins - 1)];
            assert(h.value()->run(n, shift).ok());
            assert(dev.download(*cnt, gh.data(), bins * 4ull).ok());
            assert(gh == wh);
        }
    }
    std::puts("    u32 scan/reduce: 12 sizes up to 16M elements exact (in place too); histograms 2..4096 bins exact");
}

void affine(Device& dev, std::mt19937_64& rng) {
    const std::size_t max_n = (1u << 20) + 77;
    std::vector<Aff> maps(max_n);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    for (auto& m : maps) {
        const double th = 0.2 * u(rng), s = 1.0 + 2e-4 * u(rng);
        m = {s * std::cos(th), -s * std::sin(th), s * std::sin(th), s * std::cos(th), 1e-3 * u(rng), 1e-3 * u(rng)};
    }
    auto in = buf(dev, max_n * 48), out = buf(dev, max_n * 48);
    assert(dev.upload(*in, maps.data(), max_n * 48).ok());
    auto scan = blocks::Scan::create(dev, ScanKind::AffineF64, *in, *out, max_n);
    assert(scan.ok());
    // oracle: sequential in long double; also the sequential double scan, to show what plain double costs
    std::vector<LAff> oracle(max_n);
    std::vector<Aff> seq(max_n);
    oracle[0] = {maps[0].a00, maps[0].a01, maps[0].a10, maps[0].a11, maps[0].b0, maps[0].b1};
    seq[0] = maps[0];
    for (std::size_t i = 1; i < max_n; ++i) {
        const LAff m{maps[i].a00, maps[i].a01, maps[i].a10, maps[i].a11, maps[i].b0, maps[i].b1};
        oracle[i] = compose<LAff, long double>(oracle[i - 1], m);
        seq[i] = compose<Aff, double>(seq[i - 1], maps[i]);
    }
    auto err = [&](const std::vector<Aff>& v, std::size_t n) {
        double e = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const double d[6] = {v[i].a00, v[i].a01, v[i].a10, v[i].a11, v[i].b0, v[i].b1};
            const long double o[6] = {oracle[i].a00, oracle[i].a01, oracle[i].a10, oracle[i].a11, oracle[i].b0, oracle[i].b1};
            for (int c = 0; c < 6; ++c) e = std::max(e, static_cast<double>(std::fabs(d[c] - o[c]) / std::max(1.0L, std::fabs(o[c]))));
        }
        return e;
    };
    std::vector<Aff> got(max_n);
    for (std::size_t n : {std::size_t{1}, std::size_t{3}, std::size_t{511}, std::size_t{512}, std::size_t{513}, std::size_t{1000}, max_n}) {
        assert(scan.value()->run(n).ok());
        assert(dev.download(*out, got.data(), n * 48).ok());
        const double e_gpu = err(got, n), e_seq = err(seq, n);
        std::printf("    affine scan n=%-8zu max error vs long double: GPU tree %.3g, sequential double %.3g\n", n, e_gpu, e_seq);
        assert(e_gpu <= std::max(4.0 * e_seq, 1e-13));
    }
    // race hunt: thousands of repetitions must give identical bits
    assert(scan.value()->run(max_n).ok());
    assert(dev.download(*out, got.data(), max_n * 48).ok());
    const std::uint64_t ref = fnv(got.data(), max_n * 48);
    int reps = 0;
    for (; reps < 150; ++reps) {
        assert(scan.value()->run(max_n).ok());
        assert(dev.download(*out, got.data(), max_n * 48).ok());
        assert(fnv(got.data(), max_n * 48) == ref);
    }
    auto small = blocks::Scan::create(dev, ScanKind::AffineF64, *in, *out, 3000);
    assert(small.ok());
    assert(small.value()->run(3000).ok());
    assert(dev.download(*out, got.data(), 3000 * 48).ok());
    const std::uint64_t ref_small = fnv(got.data(), 3000 * 48);
    for (; reps < 150 + 3000; ++reps) {
        assert(small.value()->run(3000).ok());
        assert(dev.download(*out, got.data(), 3000 * 48).ok());
        assert(fnv(got.data(), 3000 * 48) == ref_small);
    }
    // reduction equals the scan's last element bit for bit
    auto red = blocks::Reduce::create(dev, ScanKind::AffineF64, *in, max_n);
    assert(red.ok());
    Aff tot{};
    assert(red.value()->run(max_n, &tot).ok());
    assert(scan.value()->run(max_n).ok());
    assert(dev.download(*out, got.data(), max_n * 48).ok());
    {   // same mathematics, different association (block total vs prefix of the last element): equal within rounding
        const double a[6] = {tot.a00, tot.a01, tot.a10, tot.a11, tot.b0, tot.b1}, b[6] = {got[max_n - 1].a00, got[max_n - 1].a01, got[max_n - 1].a10,
                                                                                    got[max_n - 1].a11, got[max_n - 1].b0, got[max_n - 1].b1};
        for (int c = 0; c < 6; ++c) assert(std::fabs(a[c] - b[c]) <= 1e-12 * std::max(1.0, std::fabs(b[c])));
    }
    std::printf("    %d repetitions (150 x %zu maps, 3000 x 3000 maps) bit-identical; reduce equals the last scan element within rounding\n", reps, max_n);
}

}  // namespace

int main() {
    auto ctx = Context::create();
    if (!ctx) { std::puts("blocks test SKIPPED"); return 0; }
    std::mt19937_64 rng(77);
    for (const auto& cap : ctx.value()->enumerate()) {
        DeviceRequirements req;
        req.force_index = static_cast<int>(cap.index);
        req.cache_dir = "-";
        auto dev = ctx.value()->create_device(req);
        if (!dev.ok()) { std::printf("  %s: SKIPPED\n", cap.name.c_str()); continue; }
        std::printf("  %s\n", cap.name.c_str());
        integer_blocks(*dev.value(), rng);
        if (cap.fp64) affine(*dev.value(), rng);
        else std::puts("    no fp64: affine scan not available (advisory no_fp64)");
    }
    std::puts("blocks ok");
}

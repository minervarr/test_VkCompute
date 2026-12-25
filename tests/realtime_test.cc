// SPDX-License-Identifier: AGPL-3.0-only
// V9: low-latency ring (latency percentiles, no allocations or Vulkan calls on the consumer thread), a
// non-audio kernel (tiled matrix product) and two devices used at the same time.
#undef NDEBUG
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <random>
#include <thread>

#include "vkc/context.hh"
#include "vkc/embedded.hh"
#include "vkc/realtime.hh"

// allocation counting per thread (consumer must not allocate)
static thread_local std::uint64_t tl_allocs = 0;
void* operator new(std::size_t n) { ++tl_allocs; if (void* p = std::malloc(n)) return p; throw std::bad_alloc(); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {
using namespace vkc;

std::unique_ptr<Kernel> make_kernel(Device& dev, Spirv code, std::uint32_t buffers, std::uint32_t push, std::uint32_t lx, std::uint32_t ly = 1) {
    KernelSet set{"k", {}};
    KernelVariant v; v.name = "v"; v.code = code; v.storage_buffers = buffers; v.push_constant_bytes = push; v.local_size[0] = lx; v.local_size[1] = ly;
    set.variants.push_back(v);
    auto k = dev.create_kernel(set);
    assert(k.ok());
    return std::move(k.value());
}

void realtime_case(Device& dev, std::size_t frames, double sample_rate, int periods, std::size_t ring_periods = 6) {
    const std::size_t pb = frames * 4;
    BufferDesc d; d.size = pb; d.memory = MemoryKind::Readback; d.usage = kStorage | kTransferSrc | kTransferDst;
    auto out = dev.create_buffer(d); assert(out.ok());
    auto fill = make_kernel(dev, embedded::fill_u32(), 1, 8, 64);
    Graph g;
    struct { std::uint32_t value, count; } push{0, static_cast<std::uint32_t>(frames)};
    const NodeId node = g.dispatch(*fill, {static_cast<std::uint32_t>((frames + 63) / 64), 1, 1}, {{out.value().get(), Access::Write}}, &push, 8);
    auto cg = dev.compile(g); assert(cg.ok());
    RealtimeConfig cfg;
    cfg.graph = cg.value().get(); cfg.output = out.value().get(); cfg.period_bytes = pb; cfg.ring_periods = ring_periods;
    CompiledGraph* gp = cfg.graph;
    cfg.prepare = [gp, node, frames](std::uint64_t period) { struct { std::uint32_t v, c; } p{static_cast<std::uint32_t>(period + 1), static_cast<std::uint32_t>(frames)}; gp->set_push(node, &p, 8); };
    auto rt = Realtime::create(dev, cfg); assert(rt.ok());
    assert(rt.value()->start().ok());
    // simulated audio thread: wakes every period, pops, checks the content; must not allocate nor touch Vulkan
    std::atomic<bool> bad{false};
    std::uint64_t allocs = 1, entries = 1;
    std::thread audio([&] {
        std::vector<std::uint32_t> buf(frames);
        const std::uint64_t a0 = tl_allocs, e0 = vulkan_entries_on_this_thread();
        const auto period = std::chrono::duration<double>(static_cast<double>(frames) / sample_rate);
        auto next = std::chrono::steady_clock::now() + 20 * std::chrono::duration_cast<std::chrono::steady_clock::duration>(period);  // pre-roll
        std::this_thread::sleep_until(next);
        std::uint32_t expect = 1;
        for (int i = 0; i < periods; ++i) {
            next += std::chrono::duration_cast<std::chrono::steady_clock::duration>(period);
            std::this_thread::sleep_until(next);
            if (rt.value()->pop(buf.data())) {
                for (std::size_t j = 0; j < frames; j += 17) if (buf[j] != expect) bad = true;
                ++expect;
            }
        }
        allocs = tl_allocs - a0; entries = vulkan_entries_on_this_thread() - e0;
    });
    audio.join();
    rt.value()->stop();
    const RealtimeStats s = rt.value()->stats();
    std::printf("    %zu frames @ %.0f Hz (period %.2f ms, ring %zu = %.1f ms): rendered %llu, popped %llu, underruns %llu; submit->ring p50 %.0f us, p99 %.0f us, max %.0f us; consumer allocations %llu, Vulkan entries %llu\n",
                frames, sample_rate, 1000.0 * static_cast<double>(frames) / sample_rate, ring_periods, 1000.0 * static_cast<double>(frames * ring_periods) / sample_rate, (unsigned long long)s.produced, (unsigned long long)s.consumed,
                (unsigned long long)s.underruns, s.p50_us, s.p99_us, s.max_us, (unsigned long long)allocs, (unsigned long long)entries);
    assert(!bad && allocs == 0 && entries == 0);
    assert(s.consumed > static_cast<std::uint64_t>(periods) * 9 / 10);
    // A ring deeper than the worst GPU stall measured on any device here (~10 ms, compositor time-slicing) must never underrun.
    if (1000.0 * static_cast<double>(frames * ring_periods) / sample_rate >= 16.0) assert(s.underruns == 0);
}

void matmul_case(Device& dev, std::uint32_t M, std::uint32_t N, std::uint32_t K, std::mt19937& rng) {
    std::vector<float> a(std::size_t{M} * K), b(std::size_t{K} * N), c(std::size_t{M} * N);
    std::uniform_real_distribution<float> u(-1, 1);
    for (auto& v : a) v = u(rng);
    for (auto& v : b) v = u(rng);
    BufferDesc d; d.size = a.size() * 4; auto ba = dev.create_buffer(d); d.size = b.size() * 4; auto bb = dev.create_buffer(d); d.size = c.size() * 4; auto bc = dev.create_buffer(d);
    assert(ba.ok() && bb.ok() && bc.ok());
    assert(dev.upload(*ba.value(), a.data(), a.size() * 4).ok() && dev.upload(*bb.value(), b.data(), b.size() * 4).ok());
    auto k = make_kernel(dev, embedded::matmul_f32(), 3, 12, 16, 16);
    const std::uint32_t p[3] = {M, N, K};
    assert(dev.run(*k, {(N + 15) / 16, (M + 15) / 16, 1}, {ba.value().get(), bb.value().get(), bc.value().get()}, p, 12).ok());
    assert(dev.download(*bc.value(), c.data(), c.size() * 4).ok());
    double worst = 0;
    for (std::uint32_t i = 0; i < M; i += (M > 64 ? 7 : 1))
        for (std::uint32_t j = 0; j < N; j += (N > 64 ? 5 : 1)) {
            long double s = 0, mag = 0;
            for (std::uint32_t t = 0; t < K; ++t) { s += static_cast<long double>(a[std::size_t{i} * K + t]) * b[std::size_t{t} * N + j]; mag += std::fabs(static_cast<long double>(a[std::size_t{i} * K + t]) * b[std::size_t{t} * N + j]); }
            worst = std::max(worst, static_cast<double>(std::fabs(c[std::size_t{i} * N + j] - s) / std::max<long double>(mag, 1e-30L)));
        }
    std::printf("    matmul %ux%ux%u: max error relative to sum |a b| %.3g (%.1f eps)\n", M, N, K, worst, worst / 5.96e-8);
    assert(worst < 2e-6);
}
}  // namespace

int main() {
    auto ctx = Context::create();
    if (!ctx) { std::puts("realtime test SKIPPED"); return 0; }
    std::mt19937 rng(3);
    std::vector<std::unique_ptr<Device>> devices;
    for (const auto& cap : ctx.value()->enumerate()) {
        DeviceRequirements req; req.force_index = static_cast<int>(cap.index); req.cache_dir = "-";
        auto dev = ctx.value()->create_device(req);
        if (!dev.ok()) continue;
        std::printf("  %s\n", cap.name.c_str());
        realtime_case(*dev.value(), 256, 48000.0, 600);    // 5.33 ms periods
        realtime_case(*dev.value(), 64, 48000.0, 1500);    // 1.33 ms periods, 8 ms ring: stalls of a shared GPU show up here
        realtime_case(*dev.value(), 64, 48000.0, 1500, 12);  // same periods, 16 ms ring: must not underrun
        for (auto [m, n, k] : {std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>{1, 1, 1}, {16, 16, 16}, {17, 33, 19}, {100, 130, 70}, {512, 512, 512}, {1000, 1000, 1000}}) matmul_case(*dev.value(), m, n, k, rng);
        devices.push_back(std::move(dev.value()));
    }
    if (devices.size() >= 2) {  // both GPUs working at once from two threads, results checked
        std::atomic<int> ok{0};
        std::vector<std::thread> th;
        for (auto& d : devices) th.emplace_back([&d, &ok] { std::mt19937 r(5); for (int i = 0; i < 5; ++i) matmul_case(*d, 700, 700, 700, r); ++ok; });
        for (auto& t : th) t.join();
        assert(ok == static_cast<int>(devices.size()));
        std::puts("    two devices used concurrently from two threads: results correct");
    }
    std::puts("realtime ok");
}

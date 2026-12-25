// SPDX-License-Identifier: AGPL-3.0-only
// V4: graphs, streams, tickets. Random dependency graphs must equal the sequential CPU oracle; barriers are
// minimal in known cases; replay allocates nothing; tickets order work across streams. Every device.
#undef NDEBUG
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <random>

#include "vkc/context.hh"
#include "vkc/embedded.hh"
#include "vkc/version.hh"

// Count every C++ heap allocation so "replay allocates nothing" is a measurement, not a claim.
static std::atomic<std::size_t> g_news{0};
void* operator new(std::size_t n) { ++g_news; if (void* p = std::malloc(n ? n : 1)) return p; throw std::bad_alloc(); }
void* operator new[](std::size_t n) { ++g_news; if (void* p = std::malloc(n ? n : 1)) return p; throw std::bad_alloc(); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {

constexpr std::uint32_t kWords = 4096;  // per buffer

std::unique_ptr<vkc::Buffer> make(vkc::Device& dev, std::size_t bytes) {
    vkc::BufferDesc d;
    d.size = bytes;
    auto b = dev.create_buffer(d);
    assert(b.ok());
    return std::move(b.value());
}

struct Kernels {
    std::unique_ptr<vkc::Kernel> fill, scale3, scale5;
};

Kernels make_kernels(vkc::Device& dev) {
    Kernels k;
    vkc::KernelSet fs{"fill", {}};
    vkc::KernelVariant fv;
    fv.name = "d"; fv.code = vkc::embedded::fill_u32(); fv.push_constant_bytes = 8; fv.storage_buffers = 1;
    fs.variants.push_back(fv);
    k.fill = std::move(dev.create_kernel(fs).value());
    vkc::KernelSet ss{"scale", {}};
    vkc::KernelVariant sv;
    sv.name = "d"; sv.code = vkc::embedded::scale_u32(); sv.push_constant_bytes = 4; sv.storage_buffers = 2;
    ss.variants.push_back(sv);
    vkc::KernelOptions o3, o5;
    o3.spec = {{0, 3}}; o5.spec = {{0, 5}};
    k.scale3 = std::move(dev.create_kernel(ss, o3).value());
    k.scale5 = std::move(dev.create_kernel(ss, o5).value());
    return k;
}

// Random graphs over 6 buffers; the oracle applies the nodes in insertion order on the host.
void random_graphs(vkc::Device& dev, const Kernels& k, std::mt19937_64& rng) {
    constexpr int kBuf = 6;
    std::vector<std::unique_ptr<vkc::Buffer>> bufs;
    for (int i = 0; i < kBuf; ++i) bufs.push_back(make(dev, kWords * 4));
    auto stream = dev.create_stream();
    assert(stream.ok());
    std::uint32_t max_levels = 0, min_levels = ~0u;
    for (int trial = 0; trial < 120; ++trial) {
        std::vector<std::vector<std::uint32_t>> model(kBuf, std::vector<std::uint32_t>(kWords));
        for (int i = 0; i < kBuf; ++i) {
            for (auto& w : model[i]) w = static_cast<std::uint32_t>(rng());
            assert(dev.upload(*bufs[i], model[i].data(), kWords * 4).ok());
        }
        vkc::Graph g;
        const int nodes = 4 + static_cast<int>(rng() % 20);
        for (int n = 0; n < nodes; ++n) {
            const int a = static_cast<int>(rng() % kBuf);
            int b = static_cast<int>(rng() % kBuf);
            if (b == a) b = (b + 1) % kBuf;
            const std::uint32_t off = static_cast<std::uint32_t>(rng() % (kWords / 2)) , len = 1 + static_cast<std::uint32_t>(rng() % (kWords / 2));
            switch (rng() % 3) {
                case 0: {  // fill range
                    const std::uint32_t v = static_cast<std::uint32_t>(rng());
                    g.fill(*bufs[a], off * 4, len * 4, v);
                    for (std::uint32_t i = 0; i < len; ++i) model[a][off + i] = v;
                    break;
                }
                case 1: {  // copy range a -> b
                    const std::uint32_t doff = static_cast<std::uint32_t>(rng() % (kWords / 2));
                    g.copy(*bufs[a], off * 4, *bufs[b], doff * 4, len * 4);
                    for (std::uint32_t i = 0; i < len; ++i) model[b][doff + i] = model[a][off + i];
                    break;
                }
                default: {  // dispatch: b[0..len) = a[0..len) * m  (declares exactly the ranges it touches)
                    const bool three = rng() & 1;
                    const std::uint32_t count = len;
                    g.dispatch(three ? *k.scale3 : *k.scale5, {(count + 63) / 64, 1, 1},
                               {{bufs[a].get(), vkc::Access::Read, 0, count * 4ull}, {bufs[b].get(), vkc::Access::Write, 0, count * 4ull}}, &count, 4);
                    for (std::uint32_t i = 0; i < count; ++i) model[b][i] = model[a][i] * (three ? 3u : 5u);
                    break;
                }
            }
        }
        auto cg = dev.compile(g);
        assert(cg.ok());
        max_levels = std::max(max_levels, cg.value()->info().levels);
        min_levels = std::min(min_levels, cg.value()->info().levels);
        assert(cg.value()->info().barriers == cg.value()->info().levels - 1);
        auto t = stream.value()->submit(*cg.value());
        assert(t.ok());
        assert(stream.value()->wait(t.value()).ok());
        assert(stream.value()->done(t.value()));
        for (int i = 0; i < kBuf; ++i) {
            std::vector<std::uint32_t> back(kWords);
            assert(dev.download(*bufs[i], back.data(), kWords * 4).ok());
            assert(back == model[i]);
        }
    }
    std::printf("    120 random graphs equal the sequential oracle (levels per graph: %u..%u)\n", min_levels, max_levels);
}

vkc::GraphInfo info_of(vkc::Device& dev, const vkc::Graph& g) {
    auto cg = dev.compile(g);
    assert(cg.ok());
    return cg.value()->info();
}

void barrier_counts(vkc::Device& dev) {
    std::vector<std::unique_ptr<vkc::Buffer>> b;
    for (int i = 0; i < 8; ++i) b.push_back(make(dev, 4096));
    { vkc::Graph g;  // 8 independent fills: one level, no barrier at all
      for (int i = 0; i < 8; ++i) g.fill(*b[i], 0, 4096, i);
      auto i = info_of(dev, g); assert(i.levels == 1 && i.barriers == 0); }
    { vkc::Graph g;  // chain of 5 dependent copies: 4 barriers, the minimum possible
      for (int i = 0; i < 5; ++i) g.copy(*b[i], 0, *b[i + 1], 0, 4096);
      auto i = info_of(dev, g); assert(i.levels == 5 && i.barriers == 4); }
    { vkc::Graph g;  // diamond: A -> (B, C) -> D = 2 barriers; B and C share a level and run in parallel
      g.fill(*b[0], 0, 4096, 1);
      g.copy(*b[0], 0, *b[1], 0, 4096);
      g.copy(*b[0], 0, *b[2], 0, 4096);
      g.copy(*b[1], 0, *b[3], 0, 2048);
      g.copy(*b[2], 0, *b[3], 2048, 2048);  // disjoint halves of b3: no conflict between the last two
      auto i = info_of(dev, g); assert(i.levels == 3 && i.barriers == 2); }
    { vkc::Graph g;  // write, then two readers: 1 barrier, readers do not wait for each other
      g.fill(*b[0], 0, 4096, 1);
      g.copy(*b[0], 0, *b[1], 0, 4096);
      g.copy(*b[0], 0, *b[2], 0, 4096);
      auto i = info_of(dev, g); assert(i.levels == 2 && i.barriers == 1); }
    { vkc::Graph g;  // read then write the same buffer (WAR): 1 barrier
      g.copy(*b[0], 0, *b[1], 0, 4096);
      g.fill(*b[0], 0, 4096, 9);
      auto i = info_of(dev, g); assert(i.levels == 2 && i.barriers == 1); }
    { vkc::Graph g;  // disjoint ranges of one buffer written: no dependency
      g.fill(*b[0], 0, 2048, 1);
      g.fill(*b[0], 2048, 2048, 2);
      auto i = info_of(dev, g); assert(i.levels == 1 && i.barriers == 0); }
    { vkc::Graph g;  // validation
      g.copy(*b[0], 0, *b[0], 0, 16);
      assert(!dev.compile(g).ok()); }
    { vkc::Graph g;
      g.fill(*b[0], 2, 4, 0);
      assert(!dev.compile(g).ok()); }
    std::puts("    barriers: independent 0, chain n-1, diamond 2, readers 1, WAR 1, disjoint ranges 0");
}

void replay_without_allocating(vkc::Device& dev, const Kernels& k) {
    const std::uint32_t N = 2048;
    auto mid = make(dev, N * 4), out = make(dev, N * 4);
    vkc::Graph g;
    const std::uint32_t p0[2] = {0, N}, cnt = N;
    const vkc::NodeId nfill = g.dispatch(*k.fill, {N / 64, 1, 1}, {{mid.get(), vkc::Access::Write}}, p0, 8);
    g.dispatch(*k.scale3, {N / 64, 1, 1}, {{mid.get(), vkc::Access::Read}, {out.get(), vkc::Access::Write}}, &cnt, 4);
    auto cg = dev.compile(g);
    assert(cg.ok());
    assert(cg.value()->info().levels == 2 && cg.value()->info().barriers == 1);
    auto stream = dev.create_stream();
    assert(stream.ok());
    const bool layers = std::getenv("VK_INSTANCE_LAYERS") != nullptr;  // layers are C++ and allocate: measure only without them
    const auto before_vk = dev.allocator_stats();
    // warm-up: first submit and first re-record
    for (std::uint32_t w = 0; w < 2; ++w) {
        const std::uint32_t p[2] = {w + 1, N};
        assert(cg.value()->set_push(nfill, p, 8).ok());
        assert(stream.value()->submit(*cg.value()).ok());
    }
    std::size_t news0 = g_news.load();
    constexpr int kReplays = 1000;
    int verified = 0;
    std::size_t total_used = 0;
    for (std::uint32_t i = 0; i < kReplays; ++i) {
        const std::uint32_t p[2] = {1000 + i, N};
        assert(cg.value()->set_push(nfill, p, 8).ok());  // changes the push constants -> re-record on submit
        auto t = stream.value()->submit(*cg.value());
        assert(t.ok());
        if (i % 100 == 99) {  // verification itself allocates, so measure around it
            const std::size_t used = g_news.load() - news0;
            assert(stream.value()->wait(t.value()).ok());
            std::vector<std::uint32_t> back(N);
            assert(dev.download(*out, back.data(), N * 4).ok());
            for (std::uint32_t w = 0; w < N; ++w) assert(back[w] == (1000 + i) * 3u);
            ++verified;
            news0 = g_news.load();  // the verification's own vector is not the library's
            total_used += used;
            assert(used == 0 || layers);
        }
    }
    // pure replays: nothing changed, same command buffer resubmitted
    const std::size_t news1 = g_news.load();
    vkc::Ticket last;
    for (int i = 0; i < kReplays; ++i) last = stream.value()->submit(*cg.value()).value();
    const std::size_t pure = g_news.load() - news1;
    assert(stream.value()->wait(last).ok());
    assert(pure == 0 || layers);
    const auto after_vk = dev.allocator_stats();
    assert(after_vk.blocks == before_vk.blocks && after_vk.bytes_in_use == before_vk.bytes_in_use);  // no Vulkan memory either
    std::printf("    %d replays (%d verified): C++ heap allocations %zu (changing push constants, re-recorded) and %zu (pure resubmit); Vulkan memory unchanged\n", 2 * kReplays, verified, total_used, pure);
}

void tickets(vkc::Device& dev, std::mt19937_64& rng) {
    auto x = make(dev, 4096), y = make(dev, 4096), z = make(dev, 4096);
    vkc::Graph ga, gb, gc;
    ga.fill(*x, 0, 4096, 0);   // value patched per round through a fill node rebuilt below
    gb.copy(*x, 0, *y, 0, 4096);
    gc.copy(*y, 0, *z, 0, 4096);
    auto sa = dev.create_stream(), sb = dev.create_stream(), sc = dev.create_stream();
    assert(sa.ok() && sb.ok() && sc.ok());
    assert(sa.value()->id() != sb.value()->id());
    auto cb = dev.compile(gb), cc = dev.compile(gc);
    assert(cb.ok() && cc.ok());
    for (int round = 0; round < 200; ++round) {
        const std::uint32_t v = static_cast<std::uint32_t>(rng());
        vkc::Graph g;
        g.fill(*x, 0, 4096, v);
        auto ca = dev.compile(g);
        assert(ca.ok());
        auto ta = sa.value()->submit(*ca.value());
        auto tb = sb.value()->submit(*cb.value(), {ta.value()});      // B starts after A finished
        auto tc = sc.value()->submit(*cc.value(), {tb.value()});      // C after B (transitively after A)
        assert(ta.ok() && tb.ok() && tc.ok());
        assert(sc.value()->wait(tc.value()).ok());
        assert(sa.value()->done(ta.value()) && sb.value()->done(tb.value()));  // any stream can poll any ticket
        std::vector<std::uint32_t> back(1024);
        assert(dev.download(*z, back.data(), 4096).ok());
        for (auto w : back) assert(w == v);
    }
    vkc::Ticket future{sa.value()->last().value + 100, sa.value()->id()};
    assert(!sa.value()->done(future));
    assert(sa.value()->wait(future, 2'000'000).code == vkc::Code::Timeout);  // 2 ms, never signalled
    assert(sa.value()->done(vkc::Ticket{}));                                   // empty ticket is always done
    std::puts("    200 rounds A -> B -> C across three streams through tickets; timeout path ok");
}

}  // namespace

int main() {
    auto ctx = vkc::Context::create();
    if (!ctx || !vkc::has_embedded_kernels()) { std::puts("graph test SKIPPED"); return 0; }
    std::mt19937_64 rng(99);
    for (const auto& cap : ctx.value()->enumerate()) {
        vkc::DeviceRequirements req;
        req.force_index = static_cast<int>(cap.index);
        req.cache_dir = "-";
        auto dev = ctx.value()->create_device(req);
        if (!dev.ok()) { std::printf("  %s: SKIPPED (%s)\n", cap.name.c_str(), dev.status().message.c_str()); continue; }
        std::printf("  %s\n", cap.name.c_str());
        Kernels k = make_kernels(*dev.value());
        barrier_counts(*dev.value());
        random_graphs(*dev.value(), k, rng);
        replay_without_allocating(*dev.value(), k);
        tickets(*dev.value(), rng);
    }
    std::puts("graph ok");
}

// SPDX-License-Identifier: AGPL-3.0-only
// vkc_rtprobe DEVICE [MODE 0=sleep pacing,1=busy] [PRIORITY 0..2]: paces a 64-frame graph like an audio callback and lists every period whose submit+wait exceeds 2 ms, split into submit and wait time (where a stall lives).
#undef NDEBUG
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
#include "vkc/context.hh"
#include "vkc/embedded.hh"
using namespace vkc;
using clk = std::chrono::steady_clock;
int main(int argc, char** argv) {
    const int dev_index = argc > 1 ? std::atoi(argv[1]) : 1;
    const int mode = argc > 2 ? std::atoi(argv[2]) : 0;  // 0 sleep_until pacing, 1 busy pacing
    const int frames = 64, periods = 3000;
    auto ctx = Context::create();
    DeviceRequirements req; req.force_index = dev_index; req.cache_dir = "-"; const int pr = argc > 3 ? std::atoi(argv[3]) : 0; req.queue_priority = static_cast<QueuePriority>(pr); std::vector<Advisory> adv;
    auto dev = ctx.value()->create_device(req, &adv); for (auto& a : adv) std::printf("advisory %s: %s\n", a.code.c_str(), a.text.c_str()); std::printf("obtained priority %d\n", (int)dev.value()->queue_priority());
    BufferDesc d; d.size = frames * 4; d.memory = MemoryKind::Readback; d.usage = kStorage | kTransferSrc | kTransferDst;
    auto out = dev.value()->create_buffer(d);
    KernelSet set{"k", {}};
    KernelVariant v; v.name = "v"; v.code = embedded::fill_u32(); v.storage_buffers = 1; v.push_constant_bytes = 8; v.local_size[0] = 64;
    set.variants.push_back(v);
    auto k = dev.value()->create_kernel(set);
    Graph g;
    struct { std::uint32_t value, count; } push{0, frames};
    const NodeId node = g.dispatch(*k.value(), {1, 1, 1}, {{out.value().get(), Access::Write}}, &push, 8);
    auto cg = dev.value()->compile(g);
    auto st = dev.value()->create_stream(StreamPriority::Realtime);
    struct Rec { double t_ms, sub, wait; };
    std::vector<Rec> r; r.reserve(periods);
    const auto period = std::chrono::microseconds(1333);
    auto start = clk::now(), next = start;
    for (int i = 0; i < periods; ++i) {
        next += period;
        if (mode == 0) std::this_thread::sleep_until(next); else while (clk::now() < next) {}
        struct { std::uint32_t v, c; } p{(std::uint32_t)i + 1, frames};
        cg.value()->set_push(node, &p, 8);
        auto a = clk::now();
        auto t = st.value()->submit(*cg.value());
        auto b = clk::now();
        st.value()->wait(t.value());
        auto c = clk::now();
        r.push_back({std::chrono::duration<double, std::milli>(a - start).count(), std::chrono::duration<double, std::micro>(b - a).count(), std::chrono::duration<double, std::micro>(c - b).count()});
    }
    int stalls = 0;
    for (auto& x : r) if (x.sub + x.wait > 2000) { if (stalls < 25) std::printf("t=%8.1f ms submit %7.0f us wait %7.0f us\n", x.t_ms, x.sub, x.wait); ++stalls; }
    std::printf("stalls(>2ms): %d of %d\n", stalls, periods);
}

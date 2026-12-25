// SPDX-License-Identifier: AGPL-3.0-only
// vkc_fftprobe DEVICE [PREC 0=f32,1=f64]: time of a batched FFT (2^23 points in total) per size, GFLOP/s (5 N log2 N) and pass traffic.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "vkc/blocks.hh"
#include "vkc/context.hh"
using namespace vkc; using namespace vkc::blocks;
using clk = std::chrono::steady_clock;
int main(int argc, char** argv) {
    const int dev_index = argc > 1 ? std::atoi(argv[1]) : 1;
    const int prec = argc > 2 ? std::atoi(argv[2]) : 0;
    auto ctx = Context::create();
    DeviceRequirements req; req.force_index = dev_index; req.cache_dir = "-"; req.need_fp64 = prec == 1;
    auto dev = ctx.value()->create_device(req);
    if (!dev.ok()) { std::puts("no device"); return 1; }
    const FftPrecision fp = prec ? FftPrecision::F64 : FftPrecision::F32;
    const std::size_t cb = complex_bytes(fp), total = std::size_t{1} << 23;
    for (int lg : {8, 10, 12, 14, 16, 18, 20, 22, 23}) {
        const std::size_t n = std::size_t{1} << lg, batch = total / n;
        BufferDesc d; d.size = total * cb; d.memory = MemoryKind::DeviceLocal; d.usage = kStorage | kTransferDst | kTransferSrc;
        auto a = dev.value()->create_buffer(d), b = dev.value()->create_buffer(d);
        auto f = Fft::create(*dev.value(), fp, n, batch, *a.value(), *b.value());
        if (!f.ok()) { std::printf("2^%d: %s\n", lg, f.status().message.c_str()); continue; }
        f.value()->run();
        int it = 0; auto t0 = clk::now();
        while (std::chrono::duration<double>(clk::now() - t0).count() < 2.0) { f.value()->run(); ++it; }
        const double s = std::chrono::duration<double>(clk::now() - t0).count() / it;
        const double flops = 5.0 * double(total) * lg;
        const double passes_traffic = double(lg) * 2.0 * double(total * cb);  // what the radix-2 passes really move
        const double min_traffic = 2.0 * double(total * cb);                 // one read + one write: the floor
        std::printf("n=2^%-2d batch %-6zu %8.3f ms  %7.1f GFLOP/s  pass traffic %6.1f GB/s  vs-floor %5.1f%% (floor time %.3f ms)\n", lg, batch, s * 1e3, flops / s / 1e9, passes_traffic / s / 1e9, 100.0 * (min_traffic / 150e9) / s, min_traffic / 150e9 * 1e3);
    }
}

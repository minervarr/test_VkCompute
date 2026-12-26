// SPDX-License-Identifier: AGPL-3.0-only
// conv_create_bench -- not a ctest. Wall time of Convolver::create (kernel taps m, single precision) on the chosen device
// (VKC_DEVICE): includes the twiddle table, its upload and the transform of the kernel. Run it against two builds of the
// engine (-DVKC_SRC_DIR) to compare.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
#include "vkc/blocks.hh"
#include "vkc/context.hh"
int main() {
    auto ctx = vkc::Context::create();
    if (!ctx.ok()) { std::puts("no vulkan"); return 0; }
    vkc::DeviceRequirements req; req.cache_dir = "-";
    auto dr = ctx.value()->create_device(req);
    if (!dr.ok()) { std::puts("no device"); return 0; }
    vkc::Device& dev = *dr.value();
    for (std::size_t m : {std::size_t(1) << 10, std::size_t(1) << 14, std::size_t(1) << 18, std::size_t(1) << 20}) {
        const std::size_t lx = 1 << 16;
        auto mk = [&](std::size_t n) { vkc::BufferDesc d; d.size = n * 4; d.memory = vkc::MemoryKind::DeviceLocal; d.usage = vkc::kStorage | vkc::kTransferSrc | vkc::kTransferDst; auto b = dev.create_buffer(d); return std::move(b.value()); };
        auto h = mk(m), x = mk(lx), y = mk(lx + m);
        std::vector<float> hv(m, 0.001f); dev.upload(*h, hv.data(), m * 4);
        double best = 1e30;
        for (int r = 0; r < 4; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            auto c = vkc::blocks::Convolver::create(dev, vkc::blocks::FftPrecision::F32, *h, m, *x, *y, lx);
            auto t1 = std::chrono::steady_clock::now();
            if (!c.ok()) { std::printf("m=%zu create failed\n", m); break; }
            best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::printf("m = 2^%-2d  Convolver::create %8.2f ms\n", __builtin_ctzl(m), best);
    }
}

// SPDX-License-Identifier: AGPL-3.0-only
// V3: kernels on the GPU against a CPU oracle: descriptor path, buffer-address path, specialization and push
// constants, variant selection, pipeline cache on disk. Runs on every device; skips without Vulkan.
#undef NDEBUG
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <unistd.h>

#include "vkc/context.hh"
#include "vkc/embedded.hh"
#include "vkc/version.hh"

namespace {

using Clock = std::chrono::steady_clock;

vkc::KernelSet fill_set() {
    vkc::KernelSet s{"fill_u32", {}};
    vkc::KernelVariant v;
    v.name = "descriptor";
    v.code = vkc::embedded::fill_u32();
    v.push_constant_bytes = 8;
    v.storage_buffers = 1;
    s.variants.push_back(v);
    return s;
}

std::unique_ptr<vkc::Buffer> make(vkc::Device& dev, std::size_t bytes, vkc::MemoryKind k = vkc::MemoryKind::DeviceLocal, std::uint32_t extra = 0) {
    vkc::BufferDesc d;
    d.size = bytes;
    d.memory = k;
    d.usage = vkc::kStorage | vkc::kTransferSrc | vkc::kTransferDst | extra;
    auto b = dev.create_buffer(d);
    assert(b.ok());
    return std::move(b.value());
}

void test_device(vkc::Context& ctx, const vkc::Capabilities& cap, const std::string& cache_dir) {
    vkc::DeviceRequirements req;
    req.force_index = static_cast<int>(cap.index);
    req.need_timeline_semaphore = false;
    req.cache_dir = "-";
    auto dr = ctx.create_device(req);
    assert(dr.ok());
    vkc::Device& dev = *dr.value();
    std::mt19937_64 rng(7);

    // 1. descriptor path + push constants vs oracle, awkward sizes
    auto fill = dev.create_kernel(fill_set());
    assert(fill.ok());
    for (std::uint32_t n : {1u, 63u, 64u, 65u, 1000003u}) {
        auto buf = make(dev, n * 4u + 16);
        std::vector<std::uint32_t> sentinel(n + 4, 0xDEADBEEFu);
        assert(dev.upload(*buf, sentinel.data(), sentinel.size() * 4).ok());
        const std::uint32_t push[2] = {0xA5A5A5A5u ^ n, n};
        assert(dev.run(*fill.value(), {(n + 63) / 64, 1, 1}, {buf.get()}, push, sizeof push).ok());
        std::vector<std::uint32_t> back(n + 4);
        assert(dev.download(*buf, back.data(), back.size() * 4).ok());
        for (std::uint32_t i = 0; i < n; ++i) assert(back[i] == push[0]);
        for (std::uint32_t i = n; i < n + 4; ++i) assert(back[i] == 0xDEADBEEFu);  // no write past count
    }

    // 2. specialization constants: two pipelines of the same shader with different MUL
    vkc::KernelSet ss{"scale_u32", {}};
    vkc::KernelVariant sv;
    sv.name = "descriptor";
    sv.code = vkc::embedded::scale_u32();
    sv.push_constant_bytes = 4;
    sv.storage_buffers = 2;
    ss.variants.push_back(sv);
    const std::uint32_t N = 100000;
    std::vector<std::uint32_t> in(N);
    for (auto& x : in) x = static_cast<std::uint32_t>(rng());
    auto bin = make(dev, N * 4), bout = make(dev, N * 4);
    assert(dev.upload(*bin, in.data(), N * 4).ok());
    for (std::uint32_t mul : {7u, 0x9E3779B1u}) {
        vkc::KernelOptions o;
        o.spec = {{0, mul}};
        auto k = dev.create_kernel(ss, o);
        assert(k.ok());
        assert(dev.run(*k.value(), {(N + 63) / 64, 1, 1}, {bin.get(), bout.get()}, &N, 4).ok());
        std::vector<std::uint32_t> out(N);
        assert(dev.download(*bout, out.data(), N * 4).ok());
        for (std::uint32_t i = 0; i < N; ++i) assert(out[i] == in[i] * mul);
    }

    // 3. buffer-address path (needs bufferDeviceAddress)
    vkc::KernelSet bs{"fill_bda", {}};
    vkc::KernelVariant bv;
    bv.name = "bda";
    bv.code = vkc::embedded::fill_bda();
    bv.push_constant_bytes = 16;
    bv.needs.buffer_device_address = true;
    bs.variants.push_back(bv);
    if (cap.buffer_device_address) {
        auto k = dev.create_kernel(bs);
        assert(k.ok());
        auto buf = make(dev, 4096 * 4, vkc::MemoryKind::DeviceLocal, vkc::kDeviceAddress);
        assert(buf->device_address() != 0);
        struct { std::uint64_t addr; std::uint32_t value, count; } p{buf->device_address(), 0x12345678u, 4096};
        assert(dev.run(*k.value(), {64, 1, 1}, {}, &p, sizeof p).ok());
        std::vector<std::uint32_t> back(4096);
        assert(dev.download(*buf, back.data(), 4096 * 4).ok());
        for (auto x : back) assert(x == 0x12345678u);
    }

    // 4. variant selection and advisories
    {
        vkc::KernelSet vs{"pick", {}};
        vkc::KernelVariant hi = fill_set().variants[0], lo = fill_set().variants[0];
        hi.name = "fp64"; hi.needs.fp64 = true; hi.quality_rank = 10;
        lo.name = "plain"; lo.quality_rank = 0;
        vs.variants = {lo, hi};
        std::vector<vkc::Advisory> adv;
        auto k = dev.create_kernel(vs, {}, &adv);
        assert(k.ok());
        assert(k.value()->variant().name == (cap.fp64 ? "fp64" : "plain"));
        bool fallback = false;
        for (auto& a : adv) fallback |= a.code == "kernel_variant_fallback";
        assert(fallback == !cap.fp64);
        vkc::KernelSet none{"none", {hi}};
        none.variants[0].needs.fp64 = true;
        if (!cap.fp64) assert(!dev.create_kernel(none).ok());
        vkc::KernelSet fast{"fast", {lo}};
        fast.variants[0].precision = vkc::Precision::Fast;
        assert(!dev.create_kernel(fast).ok());  // Strict requested by default
        vkc::KernelOptions fo; fo.precision = vkc::Precision::Fast;
        assert(dev.create_kernel(fast, fo).ok());
    }

    // 5. argument validation
    {
        auto buf = make(dev, 64);
        const std::uint32_t push[2] = {1, 1};
        assert(!dev.run(*fill.value(), {1, 1, 1}, {}, push, 8).ok());               // missing buffer
        assert(!dev.run(*fill.value(), {1, 1, 1}, {buf.get()}, push, 4).ok());      // wrong push size
    }

    // 6. pipeline cache on disk: save, reload in a new Device, time both creations
    std::filesystem::remove_all(cache_dir);
    vkc::DeviceRequirements cr = req;
    cr.cache_dir = cache_dir;
    double t_cold = 0, t_warm = 0;
    {
        auto d1 = ctx.create_device(cr);
        assert(d1.ok() && d1.value()->pipeline_cache_loaded_bytes() == 0);
        auto t0 = Clock::now();
        auto k = d1.value()->create_kernel(ss);
        t_cold = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        assert(k.ok());
        assert(d1.value()->save_pipeline_cache().ok());
    }
    std::size_t files = 0, bytes = 0;
    for (auto& e : std::filesystem::directory_iterator(cache_dir)) { ++files; bytes += std::filesystem::file_size(e); }
    assert(files == 1 && bytes > 32);
    {
        auto d2 = ctx.create_device(cr);
        assert(d2.ok() && d2.value()->pipeline_cache_loaded_bytes() == bytes);
        auto t0 = Clock::now();
        auto k = d2.value()->create_kernel(ss);
        t_warm = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        assert(k.ok());
    }
    // a corrupt file must be ignored, not crash
    for (auto& e : std::filesystem::directory_iterator(cache_dir)) { FILE* f = std::fopen(e.path().c_str(), "wb"); std::fputs("garbage garbage garbage garbage garbage!", f); std::fclose(f); }
    { auto d3 = ctx.create_device(cr); assert(d3.ok() && d3.value()->pipeline_cache_loaded_bytes() == 0 && d3.value()->create_kernel(ss).ok()); }
    std::filesystem::remove_all(cache_dir);
    std::printf("  %s: ok; pipeline creation cold %.3f ms, with disk cache %.3f ms (cache file %zu bytes)\n", cap.name.c_str(), t_cold, t_warm, bytes);
}

}  // namespace

int main() {
    if (!vkc::has_embedded_kernels()) { std::puts("kernel test SKIPPED: no embedded kernels"); return 0; }
    auto ctx = vkc::Context::create();
    if (!ctx) { std::printf("kernel test SKIPPED: %s\n", ctx.status().message.c_str()); return 0; }
    const std::string dir = (std::filesystem::temp_directory_path() / ("vkc_cache_test_" + std::to_string(::getpid()))).string();
    for (const auto& cap : ctx.value()->enumerate()) test_device(*ctx.value(), cap, dir);
    std::puts("kernel ok");
}

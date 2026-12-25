// SPDX-License-Identifier: AGPL-3.0-only
// V9: storage images: round trip of both formats at several sizes (including bigger than one staging chunk) and a
// kernel that reads one image and writes another, compared with the CPU.
#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>

#include "vkc/context.hh"
#include "vkc/embedded.hh"

int main() {
    using namespace vkc;
    auto ctx = Context::create();
    if (!ctx) { std::puts("image test SKIPPED"); return 0; }
    std::mt19937 rng(21);
    for (const auto& cap : ctx.value()->enumerate()) {
        DeviceRequirements req; req.force_index = static_cast<int>(cap.index); req.cache_dir = "-";
        auto dev = ctx.value()->create_device(req);
        if (!dev.ok()) continue;
        Device& d = *dev.value();
        std::printf("  %s\n", cap.name.c_str());
        for (auto [w, h] : {std::pair<std::uint32_t, std::uint32_t>{1, 1}, {7, 5}, {64, 64}, {1000, 777}, {4096, 4096}}) {
            for (ImageFormat f : {ImageFormat::R32F, ImageFormat::RGBA32F}) {
                auto img = d.create_image({w, h, f});
                assert(img.ok());
                const std::size_t n = std::size_t{w} * h * img.value()->texel_bytes() / 4;
                std::vector<float> in(n), out(n, -1.0f);
                for (auto& v : in) v = static_cast<float>(rng() % 100000) / 7.0f;
                assert(d.upload_image(*img.value(), in.data()).ok());
                assert(d.download_image(*img.value(), out.data()).ok());
                assert(std::memcmp(in.data(), out.data(), n * 4) == 0);
            }
        }
        std::puts("    upload/download round trips exact: 5 sizes up to 4096x4096 (64 MiB RGBA32F, several staging chunks) x 2 formats");
        KernelSet set{"image_scale", {}};
        KernelVariant v; v.name = "v"; v.code = embedded::image_scale(); v.storage_images = 2; v.push_constant_bytes = 4; v.local_size[0] = 8; v.local_size[1] = 8;
        set.variants.push_back(v);
        auto k = d.create_kernel(set);
        assert(k.ok());
        const std::uint32_t w = 1001, h = 513;
        auto a = d.create_image({w, h, ImageFormat::R32F}), b = d.create_image({w, h, ImageFormat::R32F});
        assert(a.ok() && b.ok());
        std::vector<float> in(std::size_t{w} * h), out(in.size());
        for (auto& x : in) x = static_cast<float>(rng() % 1000) / 8.0f;
        assert(d.upload_image(*a.value(), in.data()).ok());
        const float scale = 1.5f;
        assert(d.run(*k.value(), {(w + 7) / 8, (h + 7) / 8, 1}, {}, {a.value().get(), b.value().get()}, &scale, 4).ok());
        assert(d.download_image(*b.value(), out.data()).ok());
        std::size_t bad = 0;
        for (std::uint32_t y = 0; y < h; ++y) for (std::uint32_t x = 0; x < w; ++x)
            if (out[std::size_t{y} * w + x] != in[std::size_t{y} * w + x] * scale + static_cast<float>(x + 2 * y)) ++bad;
        std::printf("    image kernel %ux%u: %zu texels differ from the CPU\n", w, h, bad);
        assert(bad == 0);
        assert(!d.run(*k.value(), {1, 1, 1}, {}, {a.value().get()}, &scale, 4).ok());  // wrong image count is refused
    }
    std::puts("image ok");
}

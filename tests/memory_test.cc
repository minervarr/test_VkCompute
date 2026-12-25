// SPDX-License-Identifier: AGPL-3.0-only
// V2: Device, Buffer, staging round trips in every memory kind and size, and an allocator stress test.
// Runs on every Vulkan device (skips with a message if there is none).
#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

#include "vkc/context.hh"

namespace {

std::vector<unsigned char> random_bytes(std::size_t n, std::mt19937_64& rng) {
    std::vector<unsigned char> v(n);
    for (auto& b : v) b = static_cast<unsigned char>(rng());
    return v;
}

void round_trips(vkc::Device& dev, std::mt19937_64& rng) {
    const std::size_t sizes[] = {1, 3, 4, 255, 4096, 65537, (1u << 20) + 13, 20u << 20, 40u << 20 /* dedicated */};
    const vkc::MemoryKind kinds[] = {vkc::MemoryKind::DeviceLocal, vkc::MemoryKind::Upload, vkc::MemoryKind::Readback, vkc::MemoryKind::Unified};
    for (auto kind : kinds) {
        for (std::size_t n : sizes) {
            vkc::BufferDesc d;
            d.size = n; d.memory = kind;
            auto b = dev.create_buffer(d);
            if (!b.ok()) {  // Unified may legitimately not exist on a discrete GPU
                assert(kind == vkc::MemoryKind::Unified && b.status().code == vkc::Code::Unsupported);
                continue;
            }
            auto& buf = *b.value();
            assert(buf.size() == n);
            assert((kind == vkc::MemoryKind::DeviceLocal) == (buf.mapped() == nullptr) || kind == vkc::MemoryKind::DeviceLocal);
            auto data = random_bytes(n, rng);
            assert(dev.upload(buf, data.data(), n).ok());
            std::vector<unsigned char> back(n, 0xEE);
            assert(dev.download(buf, back.data(), n).ok());
            assert(back == data);
            if (n >= 100) {  // partial write with an offset
                auto patch = random_bytes(37, rng);
                assert(dev.upload(buf, patch.data(), 37, 31).ok());
                std::copy(patch.begin(), patch.end(), data.begin() + 31);
                assert(dev.download(buf, back.data(), n).ok());
                assert(back == data);
            }
            assert(!dev.upload(buf, data.data(), n + 1).ok());  // bounds are checked
        }
    }
}

void stress(vkc::Device& dev, std::mt19937_64& rng) {
    struct Live { std::unique_ptr<vkc::Buffer> b; unsigned char tag; std::size_t n; };
    std::vector<Live> live;
    const auto before = dev.allocator_stats();
    std::size_t ops = 0;
    auto verify = [&](Live& l) {
        std::vector<unsigned char> back(l.n);
        assert(dev.download(*l.b, back.data(), l.n).ok());
        for (unsigned char c : back) assert(c == l.tag);
    };
    for (int i = 0; i < 6000; ++i) {
        if (live.size() < 400 && (live.empty() || rng() % 100 < 55)) {
            vkc::BufferDesc d;
            d.size = 1 + rng() % (rng() % 10 == 0 ? (2u << 20) : 8192);
            d.memory = (rng() % 3 == 0) ? vkc::MemoryKind::Upload : vkc::MemoryKind::DeviceLocal;
            auto b = dev.create_buffer(d);
            assert(b.ok());
            Live l{std::move(b.value()), static_cast<unsigned char>(1 + rng() % 250), d.size};
            std::vector<unsigned char> fill(l.n, l.tag);
            assert(dev.upload(*l.b, fill.data(), l.n).ok());
            live.push_back(std::move(l));
        } else {
            const std::size_t k = rng() % live.size();
            if (rng() % 4 == 0) verify(live[k]);  // memory of others must never be corrupted
            live[k] = std::move(live.back());
            live.pop_back();
        }
        ++ops;
    }
    for (auto& l : live) verify(l);
    const auto peak = dev.allocator_stats();
    assert(peak.live_allocations - before.live_allocations == live.size());
    live.clear();
    const auto after = dev.allocator_stats();
    assert(after.bytes_in_use == before.bytes_in_use && after.live_allocations == before.live_allocations);
    std::printf("    stress: %zu operations, peak reserved %.1f MiB in %u blocks, after freeing: %.1f MiB in %u blocks\n", ops,
                peak.bytes_reserved / 1048576.0, peak.blocks, after.bytes_reserved / 1048576.0, after.blocks);
    assert(after.blocks <= 6);  // bounded fragmentation: only cached empty blocks (one per used memory type) remain
}

}  // namespace

int main() {
    auto ctx = vkc::Context::create();
    if (!ctx) { std::printf("memory test SKIPPED: %s\n", ctx.status().message.c_str()); return 0; }
    std::mt19937_64 rng(2026);
    for (const auto& cap : ctx.value()->enumerate()) {
        vkc::DeviceRequirements req;
        req.force_index = static_cast<int>(cap.index);
        req.need_timeline_semaphore = false;
        std::vector<vkc::Advisory> adv;
        auto dev = ctx.value()->create_device(req, &adv);
        assert(dev.ok());
        assert(!adv.empty());
        std::printf("  device %u: %s\n", cap.index, cap.name.c_str());
        round_trips(*dev.value(), rng);
        stress(*dev.value(), rng);
        auto heaps = dev.value()->budget();
        assert(heaps.size() == cap.heaps.size());
        auto b = dev.value()->create_buffer({4096, vkc::kStorage | vkc::kTransferSrc | vkc::kTransferDst | vkc::kDeviceAddress, vkc::MemoryKind::DeviceLocal, "addr"});
        assert(b.ok() && b.value()->device_address() != 0);
        assert(!dev.value()->create_buffer(vkc::BufferDesc{}).ok());
    }
    std::puts("memory ok");
}

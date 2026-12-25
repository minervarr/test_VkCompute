// SPDX-License-Identifier: AGPL-3.0-only
// V1: loader + device enumeration. Skips (exit 0) when no Vulkan is available.
#undef NDEBUG
#include <cassert>
#include <cstdio>

#include "vkc/context.hh"

int main() {
    auto ctx = vkc::Context::create();
    if (!ctx) {
        assert(ctx.status().code == vkc::Code::Unavailable && !ctx.status().message.empty());
        std::printf("context test SKIPPED: %s\n", ctx.status().message.c_str());
        return 0;
    }
    const auto devs = ctx.value()->enumerate();
    assert(!devs.empty());
    for (const auto& c : devs) {
        assert(!c.name.empty());
        assert(c.api_version >= (1u << 22 | 1u << 12));  // >= 1.1
        assert(!c.heaps.empty() && c.device_local_bytes > 0);
        assert(!c.memory_types.empty() && !c.queue_families.empty());
        assert(c.compute_queues > 0);
        assert(c.max_workgroup_invocations >= 128);
        assert(c.timestamp_period_ns >= 0.0);
    }
    auto dev = ctx.value()->create_device({});
    assert(dev.ok());
    std::printf("context ok: %zu device(s), first: %s\n", devs.size(), devs[0].name.c_str());
}

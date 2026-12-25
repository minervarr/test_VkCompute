// SPDX-License-Identifier: AGPL-3.0-only
// Smallest useful program: prefix sum of 1..1000000 on the best GPU, checked against the closed formula.
#include <cstdio>
#include <vector>

#include "vkc/blocks.hh"
#include "vkc/context.hh"

int main() {
    auto ctx = vkc::Context::create();
    if (!ctx.ok()) { std::printf("no Vulkan: %s\n", ctx.status().message.c_str()); return 0; }
    auto dev = ctx.value()->create_device({});
    if (!dev.ok()) { std::printf("no device: %s\n", dev.status().message.c_str()); return 0; }
    const std::size_t n = 1000000;
    std::vector<std::uint32_t> data(n), sums(n);
    for (std::size_t i = 0; i < n; ++i) data[i] = 1;
    vkc::BufferDesc d;
    d.size = n * 4;
    auto in = dev.value()->create_buffer(d), out = dev.value()->create_buffer(d);
    dev.value()->upload(*in.value(), data.data(), n * 4);
    auto scan = vkc::blocks::Scan::create(*dev.value(), vkc::blocks::ScanKind::SumU32, *in.value(), *out.value(), n);
    if (!scan.ok() || !scan.value()->run(n).ok()) { std::puts("scan failed"); return 1; }
    dev.value()->download(*out.value(), sums.data(), n * 4);
    std::printf("device: %s\nscan of a million ones ends in %u (expected %zu): %s\n", dev.value()->capabilities().name.c_str(), sums[n - 1], n,
                sums[n - 1] == n ? "OK" : "WRONG");
    return sums[n - 1] == n ? 0 : 1;
}

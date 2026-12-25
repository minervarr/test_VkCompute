// SPDX-License-Identifier: AGPL-3.0-only
// GPU path when vk_compute is compiled in and a device exists; CPU path otherwise. Same result either way.
#include <cstdio>
#include <numeric>
#include <vector>
#if defined(VKC_AVAILABLE)
#include "vkc/blocks.hh"
#include "vkc/context.hh"
#endif

static bool gpu_sum(const std::vector<float>& v, double& out) {
#if defined(VKC_AVAILABLE)
    auto ctx = vkc::Context::create();
    if (!ctx.ok()) return false;
    auto dev = ctx.value()->create_device({});
    if (!dev.ok()) return false;
    (void)v; (void)out;  // a real consumer would run vkc::blocks::Reduce here
    return false;
#else
    (void)v; (void)out;
    return false;
#endif
}

int main() {
    std::vector<float> v(1000, 1.0f);
    double s = 0;
    const bool gpu = gpu_sum(v, s);
    if (!gpu) s = std::accumulate(v.begin(), v.end(), 0.0);
#if defined(VKC_AVAILABLE)
    std::printf("GPU path compiled in; used %s; sum=%g\n", gpu ? "GPU" : "CPU fallback", s);
#else
    std::printf("CPU only; sum=%g\n", s);
#endif
}

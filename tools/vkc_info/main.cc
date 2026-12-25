// SPDX-License-Identifier: AGPL-3.0-only
// vkc_info: lists every Vulkan device with what vk_compute needs to know. `--json` for machine output.
#include <cstdio>
#include <cstring>
#include <string>

#include "vkc/context.hh"
#include "vkc/version.hh"

namespace {

std::string esc(const std::string& s) {
    std::string o;
    for (char ch : s) {
        if (ch == '"' || ch == '\\') { o += '\\'; o += ch; }
        else if (static_cast<unsigned char>(ch) < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", ch); o += b; }
        else o += ch;
    }
    return o;
}
const char* kind_name(vkc::DeviceKind k) {
    switch (k) {
        case vkc::DeviceKind::Discrete: return "discrete";
        case vkc::DeviceKind::Integrated: return "integrated";
        case vkc::DeviceKind::Virtual: return "virtual";
        case vkc::DeviceKind::Cpu: return "cpu";
        default: return "other";
    }
}
std::string ver(std::uint32_t v) { return std::to_string(v >> 22) + "." + std::to_string((v >> 12) & 0x3ff) + "." + std::to_string(v & 0xfff); }
const char* yn(bool b) { return b ? "yes" : "no"; }
const char* jb(bool b) { return b ? "true" : "false"; }
double gib(std::uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0); }

void text(const vkc::Capabilities& c) {
    std::printf("Device %u: %s\n", c.index, c.name.c_str());
    std::printf("  type %s, vendor 0x%04x, device 0x%04x, API %s\n", kind_name(c.kind), c.vendor_id, c.device_id, ver(c.api_version).c_str());
    std::printf("  driver: %s %s (version 0x%x)\n", c.driver_name.c_str(), c.driver_info.c_str(), c.driver_version);
    std::printf("  arithmetic: fp64 %s, int64 %s, int16 %s, fp16 %s, int8 %s\n", yn(c.fp64), yn(c.int64), yn(c.int16), yn(c.fp16), yn(c.int8));
    const auto& f = c.float_controls;
    std::printf("  float controls (32/64): denorm preserve %s/%s, flush %s/%s; RTE %s/%s, RTZ %s/%s; signed zero/inf/nan %s/%s\n",
                yn(f.denorm_preserve32), yn(f.denorm_preserve64), yn(f.denorm_flush32), yn(f.denorm_flush64), yn(f.rounding_rte32),
                yn(f.rounding_rte64), yn(f.rounding_rtz32), yn(f.rounding_rtz64), yn(f.signed_zero_inf_nan32), yn(f.signed_zero_inf_nan64));
    std::printf("  independence: denorm %s, rounding %s\n", f.denorm_independence_all ? "all" : "partial/none", f.rounding_independence_all ? "all" : "partial/none");
    std::printf("  subgroup: size %u, compute %s, arithmetic %s, shuffle %s, ballot %s\n", c.subgroup_size, yn(c.subgroup_in_compute),
                yn(c.subgroup_arithmetic), yn(c.subgroup_shuffle), yn(c.subgroup_ballot));
    std::printf("  workgroup: %u invocations, size %ux%ux%u, shared %u B, push constants %u B, max storage range %llu B\n",
                c.max_workgroup_invocations, c.max_workgroup_size[0], c.max_workgroup_size[1], c.max_workgroup_size[2],
                c.max_shared_memory_bytes, c.max_push_constants_bytes, static_cast<unsigned long long>(c.max_storage_buffer_range));
    std::printf("  sync/address: timeline semaphore %s, buffer device address %s, memory budget %s, global priority %s, 16-bit storage %s, 8-bit storage %s\n",
                yn(c.timeline_semaphore), yn(c.buffer_device_address), yn(c.memory_budget), yn(c.global_priority), yn(c.storage_16bit), yn(c.storage_8bit));
    std::printf("  memory: largest device-local heap %.2f GiB, unified %s\n", gib(c.device_local_bytes), yn(c.unified_memory));
    for (size_t i = 0; i < c.heaps.size(); ++i) std::printf("    heap %zu: %.2f GiB%s\n", i, gib(c.heaps[i].size), c.heaps[i].device_local ? " device-local" : "");
    for (size_t i = 0; i < c.memory_types.size(); ++i) {
        const auto& t = c.memory_types[i];
        std::printf("    type %zu: heap %u%s%s%s%s%s\n", i, t.heap, t.device_local ? " device-local" : "", t.host_visible ? " host-visible" : "",
                    t.host_coherent ? " coherent" : "", t.host_cached ? " cached" : "", t.lazily_allocated ? " lazy" : "");
    }
    std::printf("  queues: %u compute total; dedicated compute %s, dedicated transfer %s; timestamp period %.3f ns\n", c.compute_queues,
                yn(c.dedicated_compute_queue), yn(c.dedicated_transfer_queue), c.timestamp_period_ns);
    for (size_t i = 0; i < c.queue_families.size(); ++i) {
        const auto& q = c.queue_families[i];
        std::printf("    family %zu: x%u%s%s%s%s, timestamp bits %u\n", i, q.count, q.graphics ? " graphics" : "", q.compute ? " compute" : "",
                    q.transfer ? " transfer" : "", q.sparse ? " sparse" : "", q.timestamp_valid_bits);
    }
    std::printf("  extensions: %zu\n\n", c.extensions.size());
}

void json(const std::vector<vkc::Capabilities>& v) {
    std::printf("{\n  \"vk_compute\": \"%s\",\n  \"devices\": [\n", vkc::version_string());
    for (size_t d = 0; d < v.size(); ++d) {
        const auto& c = v[d];
        const auto& f = c.float_controls;
        std::printf("    {\n      \"index\": %u, \"name\": \"%s\", \"type\": \"%s\", \"vendor_id\": %u, \"device_id\": %u, \"api_version\": \"%s\",\n",
                    c.index, esc(c.name).c_str(), kind_name(c.kind), c.vendor_id, c.device_id, ver(c.api_version).c_str());
        std::printf("      \"driver_name\": \"%s\", \"driver_info\": \"%s\", \"driver_version\": %u,\n", esc(c.driver_name).c_str(), esc(c.driver_info).c_str(), c.driver_version);
        std::printf("      \"fp64\": %s, \"int64\": %s, \"int16\": %s, \"fp16\": %s, \"int8\": %s,\n", jb(c.fp64), jb(c.int64), jb(c.int16), jb(c.fp16), jb(c.int8));
        std::printf("      \"float_controls\": {\"denorm_preserve32\": %s, \"denorm_preserve64\": %s, \"denorm_flush32\": %s, \"denorm_flush64\": %s, "
                    "\"rte32\": %s, \"rte64\": %s, \"rtz32\": %s, \"rtz64\": %s, \"signed_zero_inf_nan32\": %s, \"signed_zero_inf_nan64\": %s, "
                    "\"denorm_independence_all\": %s, \"rounding_independence_all\": %s},\n",
                    jb(f.denorm_preserve32), jb(f.denorm_preserve64), jb(f.denorm_flush32), jb(f.denorm_flush64), jb(f.rounding_rte32), jb(f.rounding_rte64),
                    jb(f.rounding_rtz32), jb(f.rounding_rtz64), jb(f.signed_zero_inf_nan32), jb(f.signed_zero_inf_nan64), jb(f.denorm_independence_all),
                    jb(f.rounding_independence_all));
        std::printf("      \"subgroup\": {\"size\": %u, \"compute\": %s, \"arithmetic\": %s, \"shuffle\": %s, \"ballot\": %s},\n", c.subgroup_size,
                    jb(c.subgroup_in_compute), jb(c.subgroup_arithmetic), jb(c.subgroup_shuffle), jb(c.subgroup_ballot));
        std::printf("      \"max_workgroup_invocations\": %u, \"max_workgroup_size\": [%u, %u, %u], \"max_shared_memory_bytes\": %u, \"max_push_constants_bytes\": %u, \"max_storage_buffer_range\": %llu,\n",
                    c.max_workgroup_invocations, c.max_workgroup_size[0], c.max_workgroup_size[1], c.max_workgroup_size[2], c.max_shared_memory_bytes,
                    c.max_push_constants_bytes, static_cast<unsigned long long>(c.max_storage_buffer_range));
        std::printf("      \"timeline_semaphore\": %s, \"buffer_device_address\": %s, \"memory_budget\": %s, \"global_priority\": %s, \"storage_16bit\": %s, \"storage_8bit\": %s,\n",
                    jb(c.timeline_semaphore), jb(c.buffer_device_address), jb(c.memory_budget), jb(c.global_priority), jb(c.storage_16bit), jb(c.storage_8bit));
        std::printf("      \"device_local_bytes\": %llu, \"unified_memory\": %s,\n", static_cast<unsigned long long>(c.device_local_bytes), jb(c.unified_memory));
        std::printf("      \"heaps\": [");
        for (size_t i = 0; i < c.heaps.size(); ++i)
            std::printf("%s{\"size\": %llu, \"device_local\": %s}", i ? ", " : "", static_cast<unsigned long long>(c.heaps[i].size), jb(c.heaps[i].device_local));
        std::printf("],\n      \"memory_types\": [");
        for (size_t i = 0; i < c.memory_types.size(); ++i) {
            const auto& t = c.memory_types[i];
            std::printf("%s{\"heap\": %u, \"device_local\": %s, \"host_visible\": %s, \"host_coherent\": %s, \"host_cached\": %s, \"lazy\": %s}", i ? ", " : "",
                        t.heap, jb(t.device_local), jb(t.host_visible), jb(t.host_coherent), jb(t.host_cached), jb(t.lazily_allocated));
        }
        std::printf("],\n      \"compute_queues\": %u, \"dedicated_compute_queue\": %s, \"dedicated_transfer_queue\": %s, \"timestamp_period_ns\": %.6f,\n",
                    c.compute_queues, jb(c.dedicated_compute_queue), jb(c.dedicated_transfer_queue), c.timestamp_period_ns);
        std::printf("      \"queue_families\": [");
        for (size_t i = 0; i < c.queue_families.size(); ++i) {
            const auto& q = c.queue_families[i];
            std::printf("%s{\"count\": %u, \"graphics\": %s, \"compute\": %s, \"transfer\": %s, \"sparse\": %s, \"timestamp_bits\": %u}", i ? ", " : "", q.count,
                        jb(q.graphics), jb(q.compute), jb(q.transfer), jb(q.sparse), q.timestamp_valid_bits);
        }
        std::printf("],\n      \"extension_count\": %zu\n    }%s\n", c.extensions.size(), d + 1 < v.size() ? "," : "");
    }
    std::printf("  ]\n}\n");
}

}  // namespace

int main(int argc, char** argv) {
    bool as_json = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--json")) as_json = true;
        else { std::fprintf(stderr, "usage: vkc_info [--json]\n"); return 2; }
    }
    auto ctx = vkc::Context::create();
    if (!ctx) {
        if (as_json) std::printf("{\"vk_compute\": \"%s\", \"available\": false, \"message\": \"%s\", \"devices\": []}\n", vkc::version_string(), esc(ctx.status().message).c_str());
        else std::fprintf(stderr, "vkc_info: Vulkan unavailable: %s\n", ctx.status().message.c_str());
        return 1;
    }
    const auto devs = ctx.value()->enumerate();
    if (as_json) json(devs);
    else { std::printf("vk_compute %s: %zu device(s)\n\n", vkc::version_string(), devs.size()); for (const auto& c : devs) text(c); }
    return 0;
}

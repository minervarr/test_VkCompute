// SPDX-License-Identifier: AGPL-3.0-only
// Importing a host-owned VkInstance/VkDevice: the test plays the host (creates both with plain Vulkan through the
// loader), hands them to vkc::import_device, runs work, destroys the vkc Device and checks the host device is
// still alive and usable. Skips (exit 0) when no Vulkan device exists.
#undef NDEBUG
#include <dlfcn.h>
#include <vulkan/vulkan.h>

#include <cassert>
#include <cstdio>
#include <vector>

#include "vkc/context.hh"

int main() {
    void* lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) { std::puts("import test SKIPPED: no Vulkan loader"); return 0; }
    auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(lib, "vkGetInstanceProcAddr"));
    auto create_instance = reinterpret_cast<PFN_vkCreateInstance>(gipa(nullptr, "vkCreateInstance"));
    VkApplicationInfo app{}; app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{}; ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance inst = nullptr;
    if (create_instance(&ici, nullptr, &inst) != VK_SUCCESS) { std::puts("import test SKIPPED: no instance"); return 0; }
    auto enum_pd = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(gipa(inst, "vkEnumeratePhysicalDevices"));
    auto get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(gipa(inst, "vkGetPhysicalDeviceProperties"));
    auto get_qf = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(gipa(inst, "vkGetPhysicalDeviceQueueFamilyProperties"));
    auto create_dev = reinterpret_cast<PFN_vkCreateDevice>(gipa(inst, "vkCreateDevice"));
    auto gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(gipa(inst, "vkGetDeviceProcAddr"));
    std::uint32_t n = 0;
    enum_pd(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> pds(n);
    enum_pd(inst, &n, pds.data());
    bool ran = false;
    for (VkPhysicalDevice pd : pds) {
        VkPhysicalDeviceProperties pr;
        get_props(pd, &pr);
        if (pr.apiVersion < VK_API_VERSION_1_2) continue;
        std::uint32_t nq = 0;
        get_qf(pd, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qf(nq);
        get_qf(pd, &nq, qf.data());
        std::uint32_t fam = ~0u;
        for (std::uint32_t i = 0; i < nq; ++i) if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qf[i].queueCount >= 1) { fam = i; break; }
        if (fam == ~0u) continue;
        // The "host" enables only timeline semaphores (and BDA when present is NOT requested): the import must report that.
        const std::uint32_t qcount = qf[fam].queueCount >= 2 ? 2 : 1;
        const float prio[2] = {1.0f, 1.0f};
        VkDeviceQueueCreateInfo qi{}; qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qi.queueFamilyIndex = fam; qi.queueCount = qcount; qi.pQueuePriorities = prio;
        VkPhysicalDeviceVulkan12Features f12{}; f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        f12.timelineSemaphore = VK_TRUE;
        VkDeviceCreateInfo di{}; di.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        di.pNext = &f12; di.queueCreateInfoCount = 1; di.pQueueCreateInfos = &qi;
        VkDevice host_dev = nullptr;
        if (create_dev(pd, &di, nullptr, &host_dev) != VK_SUCCESS) continue;

        vkc::ExternalDevice ext;
        ext.get_instance_proc_addr = reinterpret_cast<void*>(gipa);
        ext.instance = inst; ext.physical_device = pd; ext.device = host_dev;
        ext.queue_family = fam; ext.queue_index = qcount - 1;
        ext.cache_dir = "-";
        std::vector<vkc::Advisory> adv;
        {
            // invalid input is refused, not crashed on
            vkc::ExternalDevice bad = ext; bad.device = nullptr;
            assert(!vkc::import_device(bad).ok());
            bad = ext; bad.queue_index = 9999;
            assert(vkc::import_device(bad).status().code == vkc::Code::InvalidArgument);
            auto r = vkc::import_device(ext, &adv);
            assert(r.ok());
            vkc::Device& d = *r.value();
            assert(!d.capabilities().fp64 && !d.capabilities().buffer_device_address);  // not enabled by the host
            vkc::BufferDesc bd; bd.size = 4096;
            auto a = d.create_buffer(bd);
            assert(a.ok());
            std::vector<unsigned char> src(4096), dst(4096, 0);
            for (std::size_t i = 0; i < src.size(); ++i) src[i] = static_cast<unsigned char>(i * 7);
            assert(d.upload(*a.value(), src.data(), src.size()).ok());
            assert(d.download(*a.value(), dst.data(), dst.size()).ok());
            assert(src == dst);
            std::printf("  imported %s (family %u, queue %u): copy ok\n", pr.deviceName, fam, ext.queue_index);
        }  // vkc Device destroyed here: it must NOT destroy the host's VkDevice
        auto dwait = reinterpret_cast<PFN_vkDeviceWaitIdle>(gdpa(host_dev, "vkDeviceWaitIdle"));
        auto ddestroy = reinterpret_cast<PFN_vkDestroyDevice>(gdpa(host_dev, "vkDestroyDevice"));
        assert(dwait(host_dev) == VK_SUCCESS);  // host device still valid
        ddestroy(host_dev, nullptr);
        ran = true;
        break;
    }
    reinterpret_cast<PFN_vkDestroyInstance>(gipa(inst, "vkDestroyInstance"))(inst, nullptr);
    std::puts(ran ? "import ok" : "import test SKIPPED: no Vulkan 1.2 compute device");
}

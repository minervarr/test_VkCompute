// SPDX-License-Identifier: AGPL-3.0-only
#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <cstring>

#include "vkc/capabilities.hh"
#include "vkc/context.hh"
#include "vkc/kernel.hh"
#include "vkc/memory.hh"
#include "vkc/status.hh"
#include "vkc/stream.hh"
#include "vkc/vkc.h"
#include "vkc/version.hh"

int main() {
    assert(std::strcmp(vkc::version_string(), "1.0.0") == 0);
    assert(std::strcmp(vkc_version(), "1.0.0") == 0);
    vkc::Status ok;
    assert(ok && ok.code == vkc::Code::Ok);
    vkc::Result<int> r(7);
    assert(r.ok() && r.value() == 7);
    vkc::Result<int> bad(vkc::Status{vkc::Code::Unavailable, "no device"});
    assert(!bad.ok() && bad.status().code == vkc::Code::Unavailable);
    std::puts("smoke ok: vk_compute 1.0.0 (headers compile)");
}

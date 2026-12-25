// SPDX-License-Identifier: AGPL-3.0-only
// The GLSL -> SPIR-V -> embedded array pipeline works: the blob starts with the SPIR-V magic number.
#undef NDEBUG
#include <cassert>
#include <cstdio>

#include "vkc/embedded.hh"
#include "vkc/version.hh"

int main() {
    if (!vkc::has_embedded_kernels()) { std::puts("embedded SKIP: glslc was not available at build time"); return 0; }
    vkc::Spirv s = vkc::embedded::fill_u32();
    assert(s.words != nullptr && s.count > 5);
    assert(s.words[0] == 0x07230203u);  // SPIR-V magic
    for (vkc::Spirv k : {vkc::embedded::scale_u32(), vkc::embedded::fill_bda()}) assert(k.words && k.words[0] == 0x07230203u);
    std::printf("embedded ok: fill_u32 = %zu words\n", s.count);
}

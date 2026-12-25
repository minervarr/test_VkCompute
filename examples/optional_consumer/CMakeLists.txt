# SPDX-License-Identifier: AGPL-3.0-only
# A project that uses vk_compute only if it is there. Build both ways:
#   cmake -S examples/optional_consumer -B /tmp/oc1 -DVKC_DIR=$PWD/../src-vulkan-compute-engine          -> "GPU path compiled in"
#   cmake -S examples/optional_consumer -B /tmp/oc2 -DVKC_DIR=/does/not/exist -> "CPU only", build still succeeds
cmake_minimum_required(VERSION 3.22)
project(vkc_optional_consumer LANGUAGES CXX)
set(VKC_DIR "${CMAKE_SOURCE_DIR}/../../../src-vulkan-compute-engine" CACHE PATH "Path of the vk_compute checkout (optional)")
if(EXISTS "${VKC_DIR}/cmake/vk_compute_optional.cmake")
  include("${VKC_DIR}/cmake/vk_compute_optional.cmake")
endif()
if(NOT COMMAND vkc_use_optional)
  function(vkc_use_optional out)
    set(${out} OFF PARENT_SCOPE)
  endfunction()
  function(vkc_link_optional)
  endfunction()
endif()
vkc_use_optional(VKC_FOUND)
add_executable(app main.cc)
vkc_link_optional(app)

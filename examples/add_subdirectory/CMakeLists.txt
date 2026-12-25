# SPDX-License-Identifier: AGPL-3.0-only
# Minimal consumer: how a project that carries vk_compute as a git submodule uses it.
#   git submodule add <vk_compute> third_party/vk_compute     (then, in your CMakeLists.txt:)
#   add_subdirectory(third_party/vk_compute)  ->  target vkc::vkc
# Here the "submodule" is the sibling repository src-vulkan-compute-engine, so this folder can be built on its own:
#   cmake -S examples/add_subdirectory -B /tmp/vkc_example && cmake --build /tmp/vkc_example && /tmp/vkc_example/consumer
cmake_minimum_required(VERSION 3.20)
project(vkc_consumer LANGUAGES CXX)
set(VKC_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../src-vulkan-compute-engine" CACHE PATH "Path of src-vulkan-compute-engine")
if(NOT EXISTS "${VKC_SRC_DIR}/CMakeLists.txt")
  message(FATAL_ERROR "src-vulkan-compute-engine not found at ${VKC_SRC_DIR}; pass -DVKC_SRC_DIR=...")
endif()
add_subdirectory(${VKC_SRC_DIR} vk_compute)   # only the library is built (no tests, no tools)
add_executable(consumer main.cc)
target_link_libraries(consumer PRIVATE vkc::vkc)

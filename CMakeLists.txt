# SPDX-License-Identifier: AGPL-3.0-only
# test-vulkan-compute-engine: tests, examples-checks, tools (vkc_info, vkc_bench, probes) of the vk_compute engine.
# The engine lives in a SIBLING repository (src-vulkan-compute-engine); the documentation (manual, Lean proofs) in
# another sibling (doc-vulkan-compute-engine). Nothing is nested; override the paths with the cache variables below.
#
#   cmake -S test-vulkan-compute-engine -B build && cmake --build build && ctest --test-dir build
cmake_minimum_required(VERSION 3.22)
project(vk_compute_tests VERSION 1.0.0 LANGUAGES C CXX)

set(VKC_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../src-vulkan-compute-engine" CACHE PATH
    "Path of the vk_compute engine repository (src-vulkan-compute-engine)")
set(VKC_DOC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../doc-vulkan-compute-engine" CACHE PATH
    "Path of the vk_compute documentation repository (doc-vulkan-compute-engine): test catalogue and Lean proofs")

get_filename_component(VKC_SRC_DIR "${VKC_SRC_DIR}" ABSOLUTE BASE_DIR "${CMAKE_BINARY_DIR}")
get_filename_component(VKC_DOC_DIR "${VKC_DOC_DIR}" ABSOLUTE BASE_DIR "${CMAKE_BINARY_DIR}")
if(NOT EXISTS "${VKC_SRC_DIR}/CMakeLists.txt" OR NOT EXISTS "${VKC_SRC_DIR}/include/vkc")
  message(FATAL_ERROR
    "test-vulkan-compute-engine: the engine (src-vulkan-compute-engine) was not found at '${VKC_SRC_DIR}'.\n"
    "Clone/place src-vulkan-compute-engine next to test-vulkan-compute-engine, or pass -DVKC_SRC_DIR=/path/to/src-vulkan-compute-engine.")
endif()
if(NOT EXISTS "${VKC_DOC_DIR}/manual/chapters")
  message(WARNING "test-vulkan-compute-engine: doc-vulkan-compute-engine not found at '${VKC_DOC_DIR}'. "
                  "The meta tests vkc_catalog_check and vkc_lean_proofs will FAIL with a message. "
                  "Pass -DVKC_DOC_DIR=/path/to/doc-vulkan-compute-engine.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(VKC_BUILD_TESTS "Build the tests and the `check` target" ON)
option(VKC_BUILD_TOOLS "Build vkc_info, vkc_bench and the probes" ON)

# The engine is built as a subproject (library only).
add_subdirectory("${VKC_SRC_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/vkc_src")
set(VKC_GENERATED_DIR "${CMAKE_CURRENT_BINARY_DIR}/vkc_src/vkc_generated")

if(VKC_BUILD_TOOLS)
  foreach(t vkc_info vkc_bench vkc_rtprobe vkc_fftprobe)
    add_executable(${t} tools/${t}/main.cc)
    target_link_libraries(${t} PRIVATE vkc)
    target_compile_options(${t} PRIVATE -Wall -Wextra -Wpedantic)
  endforeach()
endif()

if(VKC_BUILD_TESTS)
  enable_testing()
  # Plain assert() programs, no framework. GPU tests must SKIP (exit 0 with a message)
  # when no usable device exists. `ninja check` builds and runs all of them.
  set(VKC_TESTS smoke embedded context range_allocator memory kernel graph math64 blocks blocks_math twiddle fft realtime image import)
  set(VKC_TEST_TARGETS)
  foreach(t IN LISTS VKC_TESTS)
    add_executable(vkc_${t}_test tests/${t}_test.cc)
    target_link_libraries(vkc_${t}_test PRIVATE vkc)
    target_compile_options(vkc_${t}_test PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
    target_include_directories(vkc_${t}_test PRIVATE "${VKC_SRC_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/tests")
    target_compile_definitions(vkc_${t}_test PRIVATE VKC_SOURCE_DIR="${VKC_SRC_DIR}")
    list(APPEND VKC_TEST_TARGETS vkc_${t}_test)
    add_test(NAME vkc_${t}_test COMMAND vkc_${t}_test)
  endforeach()
  # not a test: time to build a twiddle table, sincosl against separate cosl and sinl
  add_executable(vkc_blocks_math_bench EXCLUDE_FROM_ALL tests/blocks_math_bench.cc)
  target_include_directories(vkc_blocks_math_bench PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
  target_compile_options(vkc_blocks_math_bench PRIVATE -O2)
  add_executable(vkc_conv_create_bench EXCLUDE_FROM_ALL tests/conv_create_bench.cc)
  target_link_libraries(vkc_conv_create_bench PRIVATE vkc)
  target_compile_options(vkc_conv_create_bench PRIVATE -O2)
  add_executable(vkc_twiddle_bench EXCLUDE_FROM_ALL tests/twiddle_bench.cc)
  target_include_directories(vkc_twiddle_bench PRIVATE "${VKC_SRC_DIR}/src")
  target_compile_options(vkc_twiddle_bench PRIVATE -O2)
  add_executable(vkc_twiddle_gpu_bench EXCLUDE_FROM_ALL tests/gpu_twiddle/twiddle_gpu_bench.cc)
  target_link_libraries(vkc_twiddle_gpu_bench PRIVATE vkc)
  target_compile_options(vkc_twiddle_gpu_bench PRIVATE -O2)
  # The FFT test checks 2^24 points against a long double CPU reference: optimize it even in Debug builds.
  target_compile_options(vkc_fft_test PRIVATE -O2)
  add_executable(vkc_c_api_test tests/c_api_test.c)
  target_link_libraries(vkc_c_api_test PRIVATE vkc m)
  target_compile_options(vkc_c_api_test PRIVATE -Wall -Wextra -Wpedantic)
  target_include_directories(vkc_c_api_test PRIVATE "${VKC_GENERATED_DIR}")
  set_target_properties(vkc_c_api_test PROPERTIES C_STANDARD 11 LINKER_LANGUAGE CXX)
  list(APPEND VKC_TEST_TARGETS vkc_c_api_test)
  add_test(NAME vkc_c_api_test COMMAND vkc_c_api_test)
  # Meta tests: every ctest test must have an entry in the manual's catalogue (doc-vulkan-compute-engine); the Lean
  # proofs (doc-vulkan-compute-engine/proofs) must build without sorry.
  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    add_test(NAME vkc_catalog_check COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_test_catalog.py
             ${VKC_DOC_DIR}/manual/chapters/05-test-catalogue.tex)
  endif()
  add_test(NAME vkc_lean_proofs COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/tools/lean_check.sh ${VKC_DOC_DIR}/proofs)
  set_tests_properties(vkc_lean_proofs PROPERTIES SKIP_RETURN_CODE 77)
  set(VKC_TEST_CMDS)
  foreach(t IN LISTS VKC_TEST_TARGETS)
    list(APPEND VKC_TEST_CMDS COMMAND ${t})
  endforeach()
  # Exit code 77 means SKIPPED (no usable GPU); the tests that print SKIPPED return 0 today, see doc-vulkan-compute-engine/baseline/ctest_E5.txt.
  set_tests_properties(${VKC_TEST_TARGETS} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
  add_custom_target(check ${VKC_TEST_CMDS} DEPENDS ${VKC_TEST_TARGETS} COMMENT "Running tests")
endif()

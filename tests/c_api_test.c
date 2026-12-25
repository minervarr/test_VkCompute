/* SPDX-License-Identifier: AGPL-3.0-only */
/* V10: the whole C ABI used from a plain C program (compiled as C, not C++). */
#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "vkc/vkc.h"

/* The embedded SPIR-V of fill_u32 is a C++ constexpr array; two defines make it valid C. */
#define inline static
#define constexpr const
#include "fill_u32.spv.inc"
#undef inline
#undef constexpr

#define OK(x) do { vkc_status s_ = (x); if (s_ != VKC_OK) { fprintf(stderr, "%s failed: %d (%s)\n", #x, (int)s_, vkc_last_error()); abort(); } } while (0)

static void run_on(vkc_context* ctx, uint32_t index, int has_fp64) {
  vkc_device_options o = {(int32_t)index, 0, "-"};
  vkc_device* d = NULL;
  OK(vkc_device_create(ctx, &o, &d));

  /* buffers + custom kernel */
  enum { N = 100000 };
  vkc_buffer *a = NULL, *b = NULL;
  OK(vkc_buffer_create(d, N * 4, VKC_MEMORY_DEVICE, &a));
  OK(vkc_buffer_create(d, N * 4, VKC_MEMORY_DEVICE, &b));
  vkc_kernel* fill = NULL;
  const uint32_t local[3] = {64, 1, 1};
  OK(vkc_kernel_create(d, vkc_spirv_fill_u32, sizeof vkc_spirv_fill_u32 / 4, 1, 8, local, &fill));
  uint32_t push[2] = {7u, N};
  const uint32_t groups[3] = {(N + 63) / 64, 1, 1};
  OK(vkc_run(d, fill, groups, &a, 1, push, 8));
  uint32_t* host = malloc(N * 4);
  OK(vkc_buffer_download(d, a, host, N * 4, 0));
  for (size_t i = 0; i < N; ++i) assert(host[i] == 7u);

  /* scan / reduce / histogram on random data */
  uint32_t* want = malloc(N * 4);
  srand(1);
  uint32_t acc = 0;
  for (size_t i = 0; i < N; ++i) { host[i] = (uint32_t)rand() & 0xFFFFu; acc += host[i]; want[i] = acc; }
  OK(vkc_buffer_upload(d, a, host, N * 4, 0));
  vkc_scan* scan = NULL; OK(vkc_scan_create(d, VKC_SCAN_SUM_U32, a, b, N, &scan)); OK(vkc_scan_run(scan, N));
  uint32_t* got = malloc(N * 4);
  OK(vkc_buffer_download(d, b, got, N * 4, 0));
  assert(memcmp(got, want, N * 4) == 0);
  vkc_reduce* red = NULL; uint32_t total = 0;
  OK(vkc_reduce_create(d, VKC_SCAN_SUM_U32, a, N, &red)); OK(vkc_reduce_run(red, N, &total)); assert(total == acc);
  vkc_buffer* cnt = NULL; OK(vkc_buffer_create(d, 256 * 4, VKC_MEMORY_DEVICE, &cnt));
  vkc_histogram* hist = NULL; OK(vkc_histogram_create(d, a, cnt, N, 256, &hist)); OK(vkc_histogram_run(hist, N, 0));
  uint32_t h[256], wh[256] = {0};
  OK(vkc_buffer_download(d, cnt, h, 1024, 0));
  for (size_t i = 0; i < N; ++i) ++wh[host[i] & 255u];
  assert(memcmp(h, wh, 1024) == 0);

  /* FFT of a cosine (64 points): energy at bins 3 and 61; then the inverse returns the input */
  enum { F = 64 };
  float x[2 * F], y[2 * F];
  for (int i = 0; i < F; ++i) { x[2 * i] = (float)cos(2.0 * 3.14159265358979323846 * 3 * i / F); x[2 * i + 1] = 0; }
  vkc_buffer *fx = NULL, *fy = NULL, *fz = NULL;
  OK(vkc_buffer_create(d, sizeof x, VKC_MEMORY_DEVICE, &fx)); OK(vkc_buffer_create(d, sizeof x, VKC_MEMORY_DEVICE, &fy)); OK(vkc_buffer_create(d, sizeof x, VKC_MEMORY_DEVICE, &fz));
  OK(vkc_buffer_upload(d, fx, x, sizeof x, 0));
  vkc_fft *ff = NULL, *fi = NULL;
  OK(vkc_fft_create(d, 0, F, 1, fx, fy, 0, &ff)); OK(vkc_fft_create(d, 0, F, 1, fy, fz, 1, &fi));
  OK(vkc_fft_run(ff)); OK(vkc_buffer_download(d, fy, y, sizeof y, 0));
  assert(fabsf(y[2 * 3] - F / 2) < 1e-3f && fabsf(y[2 * 61] - F / 2) < 1e-3f && fabsf(y[2 * 10]) < 1e-3f);
  OK(vkc_fft_run(fi)); OK(vkc_buffer_download(d, fz, y, sizeof y, 0));
  for (int i = 0; i < 2 * F; ++i) assert(fabsf(y[i] - x[i]) < 1e-5f);

  /* convolution with a unit impulse delayed by 2 samples */
  float sig[1000], hh[3] = {0, 0, 1}, out[1002];
  for (int i = 0; i < 1000; ++i) sig[i] = (float)(i % 17) - 8.0f;
  vkc_buffer *bs = NULL, *bh = NULL, *bo = NULL;
  OK(vkc_buffer_create(d, sizeof sig, VKC_MEMORY_DEVICE, &bs)); OK(vkc_buffer_create(d, sizeof hh, VKC_MEMORY_DEVICE, &bh)); OK(vkc_buffer_create(d, sizeof out, VKC_MEMORY_DEVICE, &bo));
  OK(vkc_buffer_upload(d, bs, sig, sizeof sig, 0)); OK(vkc_buffer_upload(d, bh, hh, sizeof hh, 0));
  vkc_convolver* cv = NULL; OK(vkc_convolver_create(d, 0, bh, 3, bs, bo, 1000, &cv)); OK(vkc_convolver_run(cv, 1000));
  OK(vkc_buffer_download(d, bo, out, sizeof out, 0));
  for (int i = 0; i < 1002; ++i) assert(fabsf(out[i] - (i >= 2 && i - 2 < 1000 ? sig[i - 2] : 0.0f)) < 1e-4f);

  /* double precision scan only where the device has it */
  if (has_fp64) {
    vkc_buffer *da = NULL, *db = NULL;
    OK(vkc_buffer_create(d, 48 * 4, VKC_MEMORY_DEVICE, &da)); OK(vkc_buffer_create(d, 48 * 4, VKC_MEMORY_DEVICE, &db));
    vkc_scan* ds = NULL; OK(vkc_scan_create(d, VKC_SCAN_AFFINE_F64, da, db, 4, &ds)); vkc_scan_destroy(ds);
    vkc_buffer_destroy(da); vkc_buffer_destroy(db);
  } else {
    vkc_buffer *da = NULL, *db = NULL; vkc_scan* ds = NULL;
    OK(vkc_buffer_create(d, 48 * 4, VKC_MEMORY_DEVICE, &da)); OK(vkc_buffer_create(d, 48 * 4, VKC_MEMORY_DEVICE, &db));
    assert(vkc_scan_create(d, VKC_SCAN_AFFINE_F64, da, db, 4, &ds) != VKC_OK && ds == NULL);
    vkc_buffer_destroy(da); vkc_buffer_destroy(db);
  }

  /* real-time ring: a kernel writes the period number; the "audio thread" (this one) pops without Vulkan */
  enum { P = 256 };
  vkc_buffer* ro = NULL; OK(vkc_buffer_create(d, P * 4, VKC_MEMORY_READBACK, &ro));
  const uint32_t rg[3] = {P / 64, 1, 1};
  extern void prepare(void*, uint64_t, void*, size_t);
  vkc_realtime* rt = NULL;
  OK(vkc_realtime_create(d, fill, rg, &ro, 1, 8, ro, P * 4, 4, prepare, NULL, &rt));
  OK(vkc_realtime_start(rt));
  uint32_t period[P], expect = 1; int popped = 0;
  for (int tries = 0; tries < 4000 && popped < 50; ++tries) {
    if (vkc_realtime_pop(rt, period)) { assert(period[0] == expect && period[P - 1] == expect); ++expect; ++popped; }
    else usleep(200);
  }
  vkc_realtime_stop(rt);
  vkc_realtime_stats stats; vkc_realtime_stats_get(rt, &stats);
  assert(popped == 50 && stats.produced >= 50);
  printf("    realtime: %llu periods rendered, %d popped from C, p50 %.0f us\n", (unsigned long long)stats.produced, popped, stats.p50_us);

  /* error paths */
  assert(vkc_buffer_create(d, 0, VKC_MEMORY_DEVICE, &cnt) == VKC_INVALID_ARGUMENT && strlen(vkc_last_error()) > 0);
  assert(vkc_run(NULL, fill, groups, &a, 1, push, 8) == VKC_INVALID_ARGUMENT);
  assert(vkc_run(d, fill, groups, &a, 1, push, 4) == VKC_INVALID_ARGUMENT);  /* wrong push size */

  vkc_realtime_destroy(rt); vkc_buffer_destroy(ro);
  vkc_convolver_destroy(cv); vkc_buffer_destroy(bs); vkc_buffer_destroy(bh); vkc_buffer_destroy(bo);
  vkc_fft_destroy(ff); vkc_fft_destroy(fi); vkc_buffer_destroy(fx); vkc_buffer_destroy(fy); vkc_buffer_destroy(fz);
  vkc_histogram_destroy(hist); vkc_reduce_destroy(red); vkc_scan_destroy(scan);
  vkc_kernel_destroy(fill); vkc_buffer_destroy(cnt); vkc_buffer_destroy(a); vkc_buffer_destroy(b);
  free(host); free(want); free(got);
  vkc_device_destroy(d);
}

void prepare(void* user, uint64_t period, void* push, size_t bytes) {
  (void)user; (void)bytes;
  uint32_t* p = push; p[0] = (uint32_t)period + 1u; p[1] = 256u;
}

int main(void) {
  printf("  vk_compute %s from C\n", vkc_version());
  vkc_context* ctx = NULL;
  if (vkc_context_create(&ctx) != VKC_OK) { puts("c_api test SKIPPED (no Vulkan)"); return 0; }
  uint32_t n = vkc_device_count(ctx);
  for (uint32_t i = 0; i < n; ++i) {
    char name[128]; int fp64 = 0;
    OK(vkc_device_name(ctx, i, name, sizeof name, &fp64));
    printf("  %s (fp64: %s)\n", name, fp64 ? "yes" : "no");
    run_on(ctx, i, fp64);
  }
  assert(vkc_context_create(NULL) == VKC_INVALID_ARGUMENT);
  vkc_context_destroy(ctx);
  puts("c_api ok");
  return 0;
}

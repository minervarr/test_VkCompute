// SPDX-License-Identifier: AGPL-3.0-only
// vkc_bench: measures what each device really does (docs/05_pruebas_y_medidas.tex, "Protocolo de mediciones").
//   vkc_bench [--device N] [--sustain SECONDS] [--quick] [--out DIR]
// Throughput figures are medians over 1-second windows for at least --sustain seconds (default 60) so that
// clock boost and thermal throttling show up (first/last window are reported). Latencies report median and p99.
// Also the milestone M0 of musicAudioCreator. Results go to DIR (default bench_out/) as JSON and CSV.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <string>

#include "vkc/blocks.hh"
#include "vkc/context.hh"
#include "vkc/embedded.hh"
#include "vkc/version.hh"

namespace {

using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

struct Stat { double median = 0, p99 = 0, min = 0, max = 0, first = 0, last = 0; std::size_t n = 0; };
Stat make_stat(std::vector<double> v) {
    Stat s;
    if (v.empty()) return s;
    s.n = v.size(); s.first = v.front(); s.last = v.back();
    std::sort(v.begin(), v.end());
    s.min = v.front(); s.max = v.back();
    s.median = v[v.size() / 2];
    s.p99 = v[std::min(v.size() - 1, static_cast<std::size_t>(std::ceil(0.99 * static_cast<double>(v.size()))) - 1)];
    return s;
}

struct Row {
    std::string group, name, unit, note;
    Stat st;
    double seconds = 0;
};

struct Opts {
    int device = -1;
    double sustain = 60, window = 1.0;
    bool quick = false;
    std::string out = "bench_out";
    std::string only;  // run just this group (latency, memory, compute, blocks, precision)
    bool want(const char* g) const { return only.empty() || only == g; }
};

#define CHECK(expr) do { vkc::Status s_ = (expr); if (!s_.ok()) { std::fprintf(stderr, "vkc_bench: %s failed: %s\n", #expr, s_.message.c_str()); std::exit(1); } } while (0)

struct Bench {
    vkc::Device& dev;
    const vkc::Capabilities& cap;
    const Opts& o;
    std::vector<Row> rows;

    std::unique_ptr<vkc::Kernel> kernel(const char* name, vkc::Spirv code, std::uint32_t buffers, std::uint32_t push) {
        vkc::KernelSet set{name, {}};
        vkc::KernelVariant v;
        v.name = "v";
        v.code = code;
        v.storage_buffers = buffers;
        v.push_constant_bytes = push;
        v.local_size[0] = 256;
        set.variants.push_back(v);
        vkc::KernelOptions opt;
        opt.precision = vkc::Precision::Fast;
        auto k = dev.create_kernel(set, opt);
        if (!k.ok()) { std::fprintf(stderr, "vkc_bench: kernel %s: %s\n", name, k.status().message.c_str()); std::exit(1); }
        return std::move(k.value());
    }
    std::unique_ptr<vkc::Buffer> buffer(std::size_t bytes, vkc::MemoryKind k = vkc::MemoryKind::DeviceLocal) {
        vkc::BufferDesc d;
        d.size = bytes;
        d.memory = k;
        auto b = dev.create_buffer(d);
        if (!b.ok()) { std::fprintf(stderr, "vkc_bench: buffer of %zu bytes: %s\n", bytes, b.status().message.c_str()); std::exit(1); }
        return std::move(b.value());
    }
    void add(const char* group, const char* name, const char* unit, const Stat& st, double secs, std::string note = "") {
        rows.push_back({group, name, unit, std::move(note), st, secs});
        const Row& r = rows.back();
        std::printf("  %-10s %-28s %12.4g %-8s p99 %-10.4g first %-10.4g last %-10.4g n=%zu%s%s\n", group, name, r.st.median, unit, r.st.p99, r.st.first, r.st.last,
                    r.st.n, r.note.empty() ? "" : "  ", r.note.c_str());
        std::fflush(stdout);
    }

    double timed(const std::function<void()>& f) { auto t = Clock::now(); f(); return seconds_since(t); }

    // Rate per window (units/s) for at least `seconds`; each window runs `f` repeatedly for o.window seconds.
    Stat sustained(double seconds, double units_per_call, const std::function<void()>& f, double* total = nullptr) {
        std::vector<double> rates;
        auto t_all = Clock::now();
        f();  // warm-up: first launch, clocks wake up
        do {
            auto w = Clock::now();
            double n = 0;
            do { f(); n += units_per_call; } while (seconds_since(w) < o.window);
            rates.push_back(n / seconds_since(w));
        } while (seconds_since(t_all) < seconds);
        if (total) *total = seconds_since(t_all);
        return make_stat(rates);
    }
    double headline() const { return o.quick ? 0.3 : o.sustain; }
    double secondary() const { return o.quick ? 0.3 : std::min(o.sustain, 10.0); }

    // Doubles `iters` until one run takes at least the target time.
    std::uint32_t calibrate(const vkc::Kernel& k, std::vector<const vkc::Buffer*> bufs, std::uint32_t groups, std::uint32_t second_push) {
        const double target = o.quick ? 0.002 : 0.02;
        std::uint32_t iters = 16;
        for (;;) {
            std::uint32_t push[2] = {iters, second_push};
            const double t = timed([&] { CHECK(dev.run(k, {groups, 1, 1}, bufs, push, 8)); });
            if (t >= target || iters >= (1u << 26)) return iters;
            iters = t < target / 8 ? iters * 4 : iters * 2;
        }
    }

    // ---------------------------------------------------------------- latency
    void latency() {
        std::puts(" latency");
        const int reps = o.quick ? 200 : 3000;
        auto fill = kernel("fill", vkc::embedded::fill_u32(), 1, 8);
        auto b = buffer(4096);
        const std::uint32_t push[2] = {1, 64};
        std::vector<double> us;
        for (int i = 0; i < 50; ++i) CHECK(dev.run(*fill, {1, 1, 1}, {b.get()}, push, 8));  // warm-up
        for (int i = 0; i < reps; ++i) us.push_back(1e6 * timed([&] { CHECK(dev.run(*fill, {1, 1, 1}, {b.get()}, push, 8)); }));
        add("latency", "submit_roundtrip_run", "us", make_stat(us), 0, "Device::run of a 64-element dispatch, submit to fence");

        vkc::Graph g;
        g.dispatch(*fill, {1, 1, 1}, {{b.get(), vkc::Access::Write}}, push, 8);
        auto cg = dev.compile(g);
        auto st = dev.create_stream();
        CHECK(cg.status());
        us.clear();
        for (int i = 0; i < reps; ++i)
            us.push_back(1e6 * timed([&] { auto t = st.value()->submit(*cg.value()); CHECK(st.value()->wait(t.value())); }));
        add("latency", "graph_replay_roundtrip", "us", make_stat(us), 0, "Stream::submit of a compiled 1-dispatch graph + wait");

        const int chain = 256;
        std::vector<std::unique_ptr<vkc::Buffer>> small;
        for (int i = 0; i < chain; ++i) small.push_back(buffer(256));
        vkc::Graph dep, indep;
        for (int i = 0; i < chain; ++i) dep.dispatch(*fill, {1, 1, 1}, {{b.get(), vkc::Access::ReadWrite}}, push, 8);
        for (int i = 0; i < chain; ++i) indep.dispatch(*fill, {1, 1, 1}, {{small[i].get(), vkc::Access::Write}}, push, 8);
        for (auto* gp : {&dep, &indep}) {
            auto c = dev.compile(*gp);
            CHECK(c.status());
            us.clear();
            for (int i = 0; i < (o.quick ? 20 : 200); ++i)
                us.push_back(1e6 * timed([&] { auto t = st.value()->submit(*c.value()); CHECK(st.value()->wait(t.value())); }) / chain);
            add("latency", gp == &dep ? "dispatch_dependent_chain" : "dispatch_independent", "us", make_stat(us), 0,
                gp == &dep ? "per dispatch, 256 chained with a barrier between each" : "per dispatch, 256 independent in one level (no barriers)");
        }
    }

    // ---------------------------------------------------------------- memory
    void memory() {
        std::puts(" memory");
        const std::size_t big = o.quick ? (16u << 20) : (256u << 20), mid = o.quick ? (8u << 20) : (64u << 20);
        const std::uint32_t big_n = static_cast<std::uint32_t>(big / 16), mid_n = static_cast<std::uint32_t>(mid / 16);
        auto copy = kernel("copy", vkc::embedded::bench_copy(), 2, 4);
        auto write = kernel("write", vkc::embedded::bench_write(), 1, 4);
        auto read = kernel("read", vkc::embedded::bench_read(), 2, 4);
        auto a = buffer(big), b = buffer(big);
        std::vector<unsigned char> pattern(big / 64);
        for (std::size_t i = 0; i < pattern.size(); ++i) pattern[i] = static_cast<unsigned char>(i * 131 + 7);
        for (std::size_t off = 0; off < big; off += pattern.size()) CHECK(dev.upload(*a, pattern.data(), std::min(pattern.size(), big - off), off));
        double secs = 0;
        auto st = sustained(headline(), 2.0 * big / 1e9, [&] { CHECK(dev.run(*copy, {(big_n + 255) / 256, 1, 1}, {a.get(), b.get()}, &big_n, 4)); }, &secs);
        std::vector<unsigned char> back(pattern.size());
        CHECK(dev.download(*b, back.data(), back.size(), big - back.size()));  // the copy really happened
        add("memory", "device_copy", "GB/s", st, secs, "read+write counted, " + std::to_string(big >> 20) + " MiB, checked");
        if (back != std::vector<unsigned char>(pattern.begin(), pattern.end()) ) {
            // pattern repeats with period pattern.size(), so the tail equals the pattern
            std::fprintf(stderr, "vkc_bench: device_copy produced wrong data\n");
            std::exit(1);
        }
        st = sustained(secondary(), 1.0 * big / 1e9, [&] { CHECK(dev.run(*write, {(big_n + 255) / 256, 1, 1}, {b.get()}, &big_n, 4)); }, &secs);
        add("memory", "device_write", "GB/s", st, secs, "write only");
        auto flag = buffer(64);
        st = sustained(secondary(), 1.0 * big / 1e9, [&] { CHECK(dev.run(*read, {(big_n + 255) / 256, 1, 1}, {a.get(), flag.get()}, &big_n, 4)); }, &secs);
        add("memory", "device_read", "GB/s", st, secs, "read only");

        std::vector<unsigned char> host(mid, 0x5a);
        auto dl = buffer(mid);
        st = sustained(secondary(), 1.0 * mid / 1e9, [&] { CHECK(dev.upload(*dl, host.data(), mid)); }, &secs);
        add("memory", "upload_staged", "GB/s", st, secs, "Device::upload to device-local, host->staging->device");
        st = sustained(secondary(), 1.0 * mid / 1e9, [&] { CHECK(dev.download(*dl, host.data(), mid)); }, &secs);
        add("memory", "download_staged", "GB/s", st, secs, "Device::download from device-local");

        auto up = buffer(mid, vkc::MemoryKind::Upload);
        st = sustained(secondary(), 1.0 * mid / 1e9, [&] { std::memcpy(up->mapped(), host.data(), mid); }, &secs);
        add("memory", "cpu_write_mapped", "GB/s", st, secs, "memcpy into a mapped Upload buffer (CPU only)");
        std::memset(up->mapped(), 0, mid);
        st = sustained(secondary(), 1.0 * mid / 1e9, [&] { CHECK(dev.run(*read, {(mid_n + 255) / 256, 1, 1}, {up.get(), flag.get()}, &mid_n, 4)); }, &secs);
        add("memory", "gpu_read_host_visible", "GB/s", st, secs, "kernel reads host-visible Upload memory (bus or shared RAM)");
        auto uni = dev.create_buffer({mid, vkc::kStorage | vkc::kTransferSrc | vkc::kTransferDst, vkc::MemoryKind::Unified, "u"});
        if (uni.ok()) {
            std::memset(uni.value()->mapped(), 0, mid);
            st = sustained(secondary(), 1.0 * mid / 1e9, [&] { CHECK(dev.run(*read, {(mid_n + 255) / 256, 1, 1}, {uni.value().get(), flag.get()}, &mid_n, 4)); }, &secs);
            add("memory", "gpu_read_unified", "GB/s", st, secs, "kernel reads Unified (host-visible + device-local) memory, no copies");
        }
    }

    // ---------------------------------------------------------------- compute
    void compute() {
        std::puts(" compute");
        const std::uint32_t threads = 1u << 20, groups = threads / 256;
        auto out = buffer(threads * 8ull);
        double secs = 0;
        auto fma32 = kernel("fma32", vkc::embedded::bench_fma_f32(), 1, 8);
        std::uint32_t it = calibrate(*fma32, {out.get()}, groups, 0);
        auto st = sustained(headline(), 16.0 * threads * it / 1e9, [&] { const std::uint32_t p[2] = {it, 0}; CHECK(dev.run(*fma32, {groups, 1, 1}, {out.get()}, p, 8)); }, &secs);
        {   // result check: element 0 against the same chain on the CPU
            float a[8], m = 0.9999999f, c = 1.0e-7f;
            const float add[8] = {0.0f, 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f};
            for (int k = 0; k < 8; ++k) a[k] = 0.0f + add[k];
            for (std::uint32_t i = 0; i < it; ++i) for (int k = 0; k < 8; ++k) a[k] = std::fma(a[k], m, c);
            float want = a[0] + a[1] + a[2] + a[3] + a[4] + a[5] + a[6] + a[7], got = 0;
            CHECK(dev.download(*out, &got, 4));
            if (std::fabs(got - want) > 1e-4f * std::fabs(want)) { std::fprintf(stderr, "vkc_bench: fma_f32 result %g, expected %g\n", got, want); std::exit(1); }
        }
        add("compute", "fma_f32", "GFLOP/s", st, secs, "8 independent chains, " + std::to_string(it) + " iterations, result checked");
        if (cap.fp64) {
            auto fma64 = kernel("fma64", vkc::embedded::bench_fma_f64(), 1, 8);
            it = calibrate(*fma64, {out.get()}, groups, 0);
            st = sustained(headline(), 16.0 * threads * it / 1e9, [&] { const std::uint32_t p[2] = {it, 0}; CHECK(dev.run(*fma64, {groups, 1, 1}, {out.get()}, p, 8)); }, &secs);
            double a[8], m = 0.9999999999, c = 1.0e-10, got = 0;
            const double lit[8] = {0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7};
            for (int k = 0; k < 8; ++k) a[k] = 0.0 + lit[k];
            for (std::uint32_t i = 0; i < it; ++i) for (int k = 0; k < 8; ++k) a[k] = std::fma(a[k], m, c);
            const double want = a[0] + a[1] + a[2] + a[3] + a[4] + a[5] + a[6] + a[7];
            CHECK(dev.download(*out, &got, 8));
            if (std::fabs(got - want) > 1e-9 * std::fabs(want)) { std::fprintf(stderr, "vkc_bench: fma_f64 result %.17g, expected %.17g\n", got, want); std::exit(1); }
            add("compute", "fma_f64", "GFLOP/s", st, secs, "double precision, " + std::to_string(it) + " iterations, result checked");
        } else {
            add("compute", "fma_f64", "GFLOP/s", Stat{}, 0, "UNAVAILABLE: no shaderFloat64");
        }
        if (cap.int64) {
            auto i64 = kernel("int64", vkc::embedded::bench_int64(), 1, 8);
            it = calibrate(*i64, {out.get()}, groups, 0);
            st = sustained(headline(), 16.0 * threads * it / 1e9, [&] { const std::uint32_t p[2] = {it, 0}; CHECK(dev.run(*i64, {groups, 1, 1}, {out.get()}, p, 8)); }, &secs);
            std::uint64_t a[8], m = 6364136223846793005ull, c = 1442695040888963407ull, got = 0;
            for (int k = 0; k < 8; ++k) a[k] = static_cast<std::uint64_t>(k);
            for (std::uint32_t i = 0; i < it; ++i) for (int k = 0; k < 8; ++k) a[k] = a[k] * m + c;
            const std::uint64_t want = a[0] ^ a[1] ^ a[2] ^ a[3] ^ a[4] ^ a[5] ^ a[6] ^ a[7];
            CHECK(dev.download(*out, &got, 8));
            if (got != want) { std::fprintf(stderr, "vkc_bench: int64 result mismatch\n"); std::exit(1); }
            add("compute", "int64_muladd", "Gop/s", st, secs, "64-bit multiply+add (2 ops), exact result checked");
        }
        auto shared = kernel("shared", vkc::embedded::bench_shared(), 1, 4);
        {
            std::uint32_t sit = 16;
            for (;;) {
                const double t = timed([&] { CHECK(dev.run(*shared, {groups, 1, 1}, {out.get()}, &sit, 4)); });
                if (t >= (o.quick ? 0.002 : 0.02) || sit >= (1u << 24)) break;
                sit *= 2;
            }
            st = sustained(secondary(), 8.0 * threads * sit / 1e9, [&] { CHECK(dev.run(*shared, {groups, 1, 1}, {out.get()}, &sit, 4)); }, &secs);
            add("compute", "shared_memory", "GB/s", st, secs, "4-byte load + 4-byte store per thread per iteration, whole device");
        }
        if (cap.subgroup_arithmetic) {
            auto sg = kernel("subgroup", vkc::embedded::bench_subgroup(), 1, 4);
            std::uint32_t sit = 16;
            for (;;) {
                const double t = timed([&] { CHECK(dev.run(*sg, {groups, 1, 1}, {out.get()}, &sit, 4)); });
                if (t >= (o.quick ? 0.002 : 0.02) || sit >= (1u << 24)) break;
                sit *= 2;
            }
            const double sg_ops = static_cast<double>(threads) / std::max<std::uint32_t>(cap.subgroup_size, 1) * sit / 1e9;
            st = sustained(secondary(), sg_ops, [&] { CHECK(dev.run(*sg, {groups, 1, 1}, {out.get()}, &sit, 4)); }, &secs);
            add("compute", "subgroup_add", "Gop/s", st, secs, "subgroup reductions per second (subgroup size " + std::to_string(cap.subgroup_size) + ")");
        }
        {   // naive scan: independent 256-element blocks, checked against a CPU prefix sum
            const std::uint32_t n = o.quick ? (1u << 20) : (1u << 25);
            auto scan = kernel("scan", vkc::embedded::bench_scan_naive(), 2, 0);
            auto in = buffer(n * 4ull), res = buffer(n * 4ull);
            std::vector<std::uint32_t> data(n);
            std::mt19937 rng(5);
            for (auto& x : data) x = rng() & 0xFFFF;
            CHECK(dev.upload(*in, data.data(), n * 4ull));
            st = sustained(secondary(), 2.0 * n * 4 / 1e9, [&] { CHECK(dev.run(*scan, {n / 256, 1, 1}, {in.get(), res.get()})); }, &secs);
            std::vector<std::uint32_t> got(n);
            CHECK(dev.download(*res, got.data(), n * 4ull));
            for (std::uint32_t blk = 0; blk < n / 256; blk += std::max<std::uint32_t>(1, n / 256 / 64)) {
                std::uint32_t acc = 0;
                for (std::uint32_t i = 0; i < 256; ++i) { acc += data[blk * 256 + i]; if (got[blk * 256 + i] != acc) { std::fprintf(stderr, "vkc_bench: scan mismatch\n"); std::exit(1); } }
            }
            add("compute", "scan_naive_256", "GB/s", st, secs, "Hillis-Steele per 256-element block, read+write counted, checked");
        }
    }

    // ---------------------------------------------------------------- library blocks
    void blocks_group() {
        std::puts(" blocks (L2 library)");
        using vkc::blocks::ScanKind;
        // the reference every block is judged against: raw copy bandwidth with the same buffer sizes
        const std::uint32_t n = o.quick ? (1u << 22) : (1u << 25);
        auto copy = kernel("copy", vkc::embedded::bench_copy(), 2, 4);
        const std::uint32_t cn = n / 4;  // uvec4 elements covering n u32
        auto a = buffer(n * 4ull), b = buffer(n * 4ull);
        double secs = 0;
        auto cs = sustained(secondary(), 2.0 * n * 4 / 1e9, [&] { CHECK(dev.run(*copy, {(cn + 255) / 256, 1, 1}, {a.get(), b.get()}, &cn, 4)); }, &secs);
        std::vector<std::uint32_t> data(n);
        std::mt19937 rng(11);
        for (auto& x : data) x = rng() & 0xFF;
        CHECK(dev.upload(*a, data.data(), n * 4ull));
        auto scan = vkc::blocks::Scan::create(dev, ScanKind::SumU32, *a, *b, n);
        if (!scan.ok()) { std::fprintf(stderr, "scan: %s\n", scan.status().message.c_str()); std::exit(1); }
        // traffic of the three-pass scan: pass 0 reads N, pass 2 reads N and writes N  =>  3 N elements
        auto st = sustained(secondary(), 3.0 * n * 4 / 1e9, [&] { CHECK(scan.value()->run(n)); }, &secs);
        std::vector<std::uint32_t> back(n);
        CHECK(dev.download(*b, back.data(), n * 4ull));
        std::uint32_t acc = 0;
        for (std::uint32_t i = 0; i < n; ++i) { acc += data[i]; if (back[i] != acc) { std::fprintf(stderr, "vkc_bench: scan_u32 result wrong at %u\n", i); std::exit(1); } }
        char note[200];
        std::snprintf(note, sizeof note, "3-pass scan, traffic 3N counted, checked; = %.0f%% of the raw copy bandwidth measured now (%.1f GB/s)", 100.0 * st.median / cs.median, cs.median);
        add("blocks", "scan_u32", "GB/s", st, secs, note);
        // effective rate as the user sees it: N elements in, N out (2N)
        Stat eff = st;
        for (double* v : {&eff.median, &eff.p99, &eff.min, &eff.max, &eff.first, &eff.last}) *v *= 2.0 / 3.0;
        add("blocks", "scan_u32_effective", "GB/s", eff, secs, "same measurement counting only N read + N written");
        auto red = vkc::blocks::Reduce::create(dev, ScanKind::SumU32, *a, n);
        CHECK(red.status());
        std::uint32_t total = 0;
        st = sustained(secondary(), 1.0 * n * 4 / 1e9, [&] { CHECK(red.value()->run(n, &total)); }, &secs);
        if (total != acc) { std::fprintf(stderr, "vkc_bench: reduce_u32 result wrong\n"); std::exit(1); }
        std::snprintf(note, sizeof note, "traffic N read (+ one download per call); %.0f%% of copy", 100.0 * st.median / cs.median);
        add("blocks", "reduce_u32", "GB/s", st, secs, note);
        auto cnt = buffer(256 * 4);
        auto hist = vkc::blocks::Histogram::create(dev, *a, *cnt, n, 256);
        CHECK(hist.status());
        st = sustained(secondary(), 1.0 * n * 4 / 1e9, [&] { CHECK(hist.value()->run(n)); }, &secs);
        std::vector<std::uint32_t> h(256);
        CHECK(dev.download(*cnt, h.data(), 1024));
        std::uint64_t sum = 0;
        for (auto c : h) sum += c;
        if (sum != n) { std::fprintf(stderr, "vkc_bench: histogram counts do not add up\n"); std::exit(1); }
        add("blocks", "histogram_256", "GB/s", st, secs, "256 bins, shared-memory per workgroup, exact counts, checked");
        if (cap.fp64) {
            const std::uint32_t m = o.quick ? (1u << 18) : (1u << 22);
            auto ma = buffer(m * 48ull), mb = buffer(m * 48ull);
            std::vector<double> maps(6ull * m);
            for (std::uint32_t i = 0; i < m; ++i) { double* p = &maps[6ull * i]; p[0] = p[3] = 0.9999; p[1] = -0.01; p[2] = 0.01; p[4] = 1e-3; p[5] = 0; }
            CHECK(dev.upload(*ma, maps.data(), m * 48ull));
            auto as = vkc::blocks::Scan::create(dev, ScanKind::AffineF64, *ma, *mb, m);
            CHECK(as.status());
            st = sustained(secondary(), 3.0 * m * 48 / 1e9, [&] { CHECK(as.value()->run(m)); }, &secs);
            Stat rate = st;
            for (double* v : {&rate.median, &rate.p99, &rate.min, &rate.max, &rate.first, &rate.last}) *v = *v / (3.0 * 48 / 1e9) / 1e6;  // Melements/s
            std::snprintf(note, sizeof note, "2x2 affine maps (48 B), double precision; traffic 3N counted = %.1f GB/s", st.median);
            add("blocks", "scan_affine_f64", "Mmaps/s", rate, secs, note);
        }
    }

    // ---------------------------------------------------------------- precision
    template <class F, class U>
    void probe(const char* tag, vkc::Spirv code, std::uint32_t mant_bits, int exp_range) {
        const std::uint32_t n = 1u << 20;
        auto k = kernel(tag, code, 4, 4);
        std::mt19937_64 rng(1234);
        auto gen = [&] {
            const int e = static_cast<int>(rng() % (2 * exp_range + 1)) - exp_range;
            const double m = 1.0 + static_cast<double>(rng() >> (64 - mant_bits)) / static_cast<double>(1ull << mant_bits);
            return static_cast<F>(std::ldexp(m, e));
        };
        std::vector<F> a(n), b(n), c(n), out(5ull * n);
        for (std::uint32_t i = 0; i < n; ++i) { a[i] = gen(); b[i] = gen(); c[i] = gen(); }
        auto ba = buffer(n * sizeof(F)), bb = buffer(n * sizeof(F)), bc = buffer(n * sizeof(F)), bo = buffer(5ull * n * sizeof(F));
        CHECK(dev.upload(*ba, a.data(), n * sizeof(F))); CHECK(dev.upload(*bb, b.data(), n * sizeof(F))); CHECK(dev.upload(*bc, c.data(), n * sizeof(F)));
        CHECK(dev.run(*k, {n / 64, 1, 1}, {ba.get(), bb.get(), bc.get(), bo.get()}, &n, 4));
        CHECK(dev.download(*bo, out.data(), 5ull * n * sizeof(F)));
        const char* names[5] = {"add", "mul", "fma", "div", "sqrt"};
        for (int op = 0; op < 5; ++op) {
            std::uint64_t max_ulp = 0, inexact = 0;
            double sum = 0;
            for (std::uint32_t i = 0; i < n; ++i) {
                F want;
                switch (op) {
                    case 0: want = a[i] + b[i]; break;
                    case 1: want = a[i] * b[i]; break;
                    case 2: want = std::fma(a[i], b[i], c[i]); break;
                    case 3: want = a[i] / b[i]; break;
                    default: want = std::sqrt(a[i]); break;
                }
                U x, y;
                std::memcpy(&x, &want, sizeof x);
                std::memcpy(&y, &out[5ull * i + op], sizeof y);
                const std::uint64_t d = x > y ? x - y : y - x;  // all values are positive finite: bit order = value order
                max_ulp = std::max(max_ulp, d);
                inexact += d != 0;
                sum += static_cast<double>(d);
            }
            Stat s;
            s.median = s.max = s.p99 = s.first = s.last = static_cast<double>(max_ulp);
            s.n = n;
            char note[160];
            std::snprintf(note, sizeof note, "max error vs CPU correctly rounded; %.4f%% of %u results differ, mean %.4g ulp", 100.0 * inexact / n, n, sum / n);
            add("precision", (std::string(tag) + "_" + names[op]).c_str(), "ulp", s, 0, note);
        }
    }

    void precision() {
        std::puts(" precision (GPU result vs the correctly rounded CPU result, ulp of difference)");
        probe<float, std::uint32_t>("f32", vkc::embedded::probe_f32(), 23, 30);
        if (cap.fp64) probe<double, std::uint64_t>("f64", vkc::embedded::probe_f64(), 52, 60);
        else add("precision", "f64", "ulp", Stat{}, 0, "UNAVAILABLE: no shaderFloat64");
    }
};

std::string iso_now(bool compact) {
    std::time_t t = std::time(nullptr);
    std::tm tm{};
    gmtime_r(&t, &tm);
    char b[40];
    std::strftime(b, sizeof b, compact ? "%Y%m%dT%H%M%SZ" : "%Y-%m-%dT%H:%M:%SZ", &tm);
    return b;
}

std::string json_str(const std::string& s) {
    std::string o = "\"";
    for (char c : s) { if (c == '"' || c == '\\') { o += '\\'; o += c; } else if (static_cast<unsigned char>(c) < 0x20) o += ' '; else o += c; }
    return o + "\"";
}

std::string power_state() {
    namespace fs = std::filesystem;
    std::string s;
    std::error_code ec;
    for (auto& e : fs::directory_iterator("/sys/class/power_supply", ec)) {
        const std::string n = e.path().filename().string();
        std::ifstream t(e.path() / "type"), on(e.path() / "online"), cap(e.path() / "capacity"), st(e.path() / "status");
        std::string type, online, capacity, status;
        t >> type; on >> online; cap >> capacity; st >> status;
        if (type == "Mains") s += n + " online=" + online + "; ";
        if (type == "Battery") s += n + " " + status + " " + capacity + "%; ";
    }
    return s.empty() ? "unknown" : s;
}

void write_results(const Opts& o, const vkc::Capabilities& cap, const std::vector<Row>& rows, const std::string& power, const std::string& stamp) {
    std::filesystem::create_directories(o.out);
    std::string safe = cap.name;
    for (char& c : safe) if (!std::isalnum(static_cast<unsigned char>(c))) c = '_';
    const std::string base = o.out + "/" + stamp + "_dev" + std::to_string(cap.index) + "_" + safe;
    std::ofstream j(base + ".json");
    j << "{\n  \"tool\": \"vkc_bench\", \"vk_compute\": \"" << vkc::version_string() << "\", \"time\": " << json_str(iso_now(false)) << ",\n";
    j << "  \"device\": {\"index\": " << cap.index << ", \"name\": " << json_str(cap.name) << ", \"driver\": " << json_str(cap.driver_name + " " + cap.driver_info)
      << ", \"fp64\": " << (cap.fp64 ? "true" : "false") << ", \"unified_memory\": " << (cap.unified_memory ? "true" : "false") << "},\n";
    j << "  \"power\": " << json_str(power) << ", \"sustain_s\": " << o.sustain << ", \"window_s\": " << o.window << ", \"quick\": " << (o.quick ? "true" : "false") << ",\n  \"results\": [\n";
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const Row& r = rows[i];
        j << "    {\"group\": " << json_str(r.group) << ", \"name\": " << json_str(r.name) << ", \"unit\": " << json_str(r.unit) << ", \"median\": " << r.st.median
          << ", \"p99\": " << r.st.p99 << ", \"min\": " << r.st.min << ", \"max\": " << r.st.max << ", \"first\": " << r.st.first << ", \"last\": " << r.st.last
          << ", \"samples\": " << r.st.n << ", \"seconds\": " << r.seconds << ", \"note\": " << json_str(r.note) << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    j << "  ]\n}\n";
    std::ofstream c(base + ".csv");
    c << "group,name,unit,median,p99,min,max,first,last,samples,seconds,note\n";
    for (const Row& r : rows)
        c << r.group << ',' << r.name << ',' << r.unit << ',' << r.st.median << ',' << r.st.p99 << ',' << r.st.min << ',' << r.st.max << ',' << r.st.first << ',' << r.st.last
          << ',' << r.st.n << ',' << r.seconds << ",\"" << r.note << "\"\n";
    std::printf("  written: %s.json / .csv\n", base.c_str());
}

}  // namespace

int main(int argc, char** argv) {
    Opts o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--quick") { o.quick = true; o.window = 0.1; }
        else if (a == "--device" && i + 1 < argc) o.device = std::atoi(argv[++i]);
        else if (a == "--sustain" && i + 1 < argc) o.sustain = std::atof(argv[++i]);
        else if (a == "--out" && i + 1 < argc) o.out = argv[++i];
        else if (a == "--only" && i + 1 < argc) o.only = argv[++i];
        else { std::fprintf(stderr, "usage: vkc_bench [--device N] [--sustain SECONDS] [--quick] [--out DIR] [--only GROUP]\n"); return 2; }
    }
    if (!vkc::has_embedded_kernels()) { std::fprintf(stderr, "vkc_bench: built without embedded kernels (glslc missing)\n"); return 1; }
    auto ctx = vkc::Context::create();
    if (!ctx) { std::fprintf(stderr, "vkc_bench: Vulkan unavailable: %s\n", ctx.status().message.c_str()); return 1; }
    const std::string power = power_state(), stamp = iso_now(true);
    std::printf("vkc_bench (vk_compute %s) %s\npower: %s\n%s\n", vkc::version_string(), iso_now(false).c_str(), power.c_str(),
                o.quick ? "QUICK mode: short runs, numbers are NOT sustained figures" : ("sustained windows of " + std::to_string(o.window) + " s, headline tests for >= " + std::to_string(o.sustain) + " s").c_str());
    for (const auto& cap : ctx.value()->enumerate()) {
        if (o.device >= 0 && static_cast<int>(cap.index) != o.device) continue;
        vkc::DeviceRequirements req;
        req.force_index = static_cast<int>(cap.index);
        req.cache_dir = "-";
        auto dev = ctx.value()->create_device(req);
        if (!dev.ok()) { std::printf("device %u %s: skipped (%s)\n", cap.index, cap.name.c_str(), dev.status().message.c_str()); continue; }
        std::printf("\ndevice %u: %s (%s)\n", cap.index, cap.name.c_str(), cap.driver_info.c_str());
        Bench b{*dev.value(), cap, o, {}};
        if (o.want("latency")) b.latency();
        if (o.want("memory")) b.memory();
        if (o.want("compute")) b.compute();
        if (o.want("blocks")) b.blocks_group();
        if (o.want("precision")) b.precision();
        write_results(o, cap, b.rows, power, stamp);
    }
    return 0;
}

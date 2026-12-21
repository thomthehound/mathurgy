#pragma once
#include "gemm_cases.hpp"
#include <mathurgy/gpu/reduction.hpp>
#include <cmath>

namespace mathurgy::qualification {

template<class Device>
void qualify_async(Device& device, const std::filesystem::path& shaders) {
    using gpu::memory;
    auto gemm = device.create_pipeline(gpu::kernel::gemm, shaders);
    auto reduce = device.create_pipeline(gpu::kernel::reduce_fp32, shaders);
    constexpr gpu::dimensions d{17, 13, 19};
    std::vector<float> a(d.rows * d.inner), b(d.inner * d.cols);
    for (unsigned i = 0; i < b.size(); ++i) b[i] = float(int(i % 11) - 5);
    auto ha = device.allocate(a.size() * sizeof(float), memory::upload);
    auto ha_next = device.allocate(ha.size(), memory::upload);
    auto hb = device.allocate(b.size() * sizeof(float), memory::upload);
    hb.write(std::as_bytes(std::span(b)));
    auto da = device.allocate(ha.size(), memory::device);
    auto db = device.allocate(hb.size(), memory::device);
    auto dc = device.allocate(d.rows * d.cols * sizeof(float), memory::device);
    auto total = device.allocate(sizeof(float), memory::device);
    auto first = device.allocate(dc.size(), memory::readback);
    auto second = device.allocate(dc.size(), memory::readback);
    auto rewritten = device.allocate(dc.size(), memory::readback);
    auto read_total = device.allocate(sizeof(float), memory::readback);
    const auto prepare = [&](auto& upload, unsigned seed) {
        for (unsigned i = 0; i < a.size(); ++i)
            a[i] = float(int((i + seed) % 7) - 3);
        upload.write(std::as_bytes(std::span(a)));
        std::vector<float> expected(d.rows * d.cols);
        for (unsigned row = 0; row < d.rows; ++row)
            for (unsigned col = 0; col < d.cols; ++col)
                for (unsigned k = 0; k < d.inner; ++k)
                    expected[row * d.cols + col] += a[row * d.inner + k] * b[k * d.cols + col];
        return expected;
    };
    std::uint64_t previous = 0;
    for (unsigned pass = 0; pass < 4; ++pass) {
        const auto expected_first = prepare(ha, pass);
        device.begin();
        device.copy(ha, da); device.copy(hb, db);
        gpu::gemm(device, gemm, d, da, db, dc);
        const auto s1 = device.submit_async();

        // CPU prepares an independent allocation while the first batch can run.
        const auto expected_second = prepare(ha_next, pass + 2);
        if (!device.try_begin()) throw std::runtime_error("second recording context unavailable");
        gpu::reduce_blocks_32(device, reduce, d.rows * d.cols, 256, dc, total);
        decltype(&dc) sources[]{&dc, &total};
        device.prepare_copy_sources(sources);
        device.copy(dc, first);
        device.copy(total, read_total);
        // The product has been read as an SRV and a copy source after
        // submission decay; rewrite it in this same recording.
        device.copy(ha_next, da);
        gpu::gemm(device, gemm, d, da, db, dc);
        device.copy(dc, rewritten);
        const auto s2 = device.submit_async();

        device.begin_trace(2);
        device.copy(ha_next, da);
        device.mark_timestamp();
        gpu::gemm(device, gemm, d, da, db, dc);
        device.mark_timestamp();
        device.copy(dc, second);
        const auto s3 = device.submit_async();
        (void)device.ready(s1);
        device.wait(s3);
        if (!(previous < s1 && s1 < s2 && s2 < s3))
            throw std::runtime_error("submission numbering mismatch");
        if (!device.ready(s1) || !device.ready(s2) || !device.ready(s3) ||
            (previous && !device.ready(previous)))
            throw std::runtime_error("submission completion mismatch");
        device.wait(s1);
        const auto elapsed = device.elapsed_ms();
        if (!std::isfinite(elapsed) || elapsed <= 0)
            throw std::runtime_error("invalid asynchronous timestamp interval");
        const auto intervals=device.trace_intervals_ms();
        double total=0.;
        for (double interval:intervals) {
            if (!std::isfinite(interval) || interval<0)
                throw std::runtime_error("invalid asynchronous trace interval");
            total+=interval;
        }
        if (intervals.size()!=3 || std::abs(total-elapsed)>1e-9*elapsed)
            throw std::runtime_error("asynchronous trace endpoint mismatch");
        std::vector<float> observed_first(expected_first.size()), observed_second(expected_second.size()),
                           observed_rewritten(expected_second.size());
        std::array<float, 1> observed_total{};
        first.read(std::as_writable_bytes(std::span(observed_first)));
        second.read(std::as_writable_bytes(std::span(observed_second)));
        rewritten.read(std::as_writable_bytes(std::span(observed_rewritten)));
        read_total.read(std::as_writable_bytes(std::span(observed_total)));
        float sum = 0;
        for (auto v : expected_first) sum += v;
        if (observed_first != expected_first || observed_second != expected_second ||
            observed_rewritten != expected_second || observed_total[0] != sum)
            throw std::runtime_error("asynchronous numerical composition mismatch");
        previous = s3;
    }
    // A retired producer is shared by independently submitted readers.
    // An overwrite must still respect the most recent reader.
    const auto expected_first = prepare(ha, 17);
    const auto expected_second = prepare(ha_next, 19);
    auto dc_next = device.allocate(dc.size(), memory::device);
    auto dc_final = device.allocate(dc.size(), memory::device);
    device.begin();
    device.copy(ha, da); device.copy(hb, db);
    device.submit();

    device.begin();
    gpu::gemm(device, gemm, d, da, db, dc);
    device.copy(dc, first);
    const auto s1 = device.submit_async();

    device.begin();
    gpu::gemm(device, gemm, d, da, db, dc_next);
    device.copy(dc_next, second);
    const auto s2 = device.submit_async();

    device.begin();
    device.copy(ha_next, da);
    gpu::gemm(device, gemm, d, da, db, dc_final);
    device.copy(dc_final, rewritten);
    const auto s3 = device.submit_async();
    device.wait(s3);
    if (!(previous < s1 && s1 < s2 && s2 < s3) ||
        !device.ready(s1) || !device.ready(s2) || !device.ready(s3))
        throw std::runtime_error("retired producer submission mismatch");
    std::vector<float> observed_first(expected_first.size()),
                       observed_second(expected_first.size()),
                       observed_rewritten(expected_second.size());
    first.read(std::as_writable_bytes(std::span(observed_first)));
    second.read(std::as_writable_bytes(std::span(observed_second)));
    rewritten.read(std::as_writable_bytes(std::span(observed_rewritten)));
    if (observed_first != expected_first || observed_second != expected_first ||
        observed_rewritten != expected_second)
        throw std::runtime_error("retired producer dependency mismatch");
    std::cout << "Asynchronous submission: 16 batches, cross-submission dependencies, context reuse and exact results\n";
}
}

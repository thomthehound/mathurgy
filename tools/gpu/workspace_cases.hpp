#pragma once
#include "gemm_cases.hpp"
#include <mathurgy/gpu/workspace_pool.hpp>
#include <mathurgy/gpu/reduction.hpp>

namespace mathurgy::qualification {

template<class Device>
void qualify_workspace(Device& device, const std::filesystem::path& shaders) {
    using gpu::memory;
    auto gemm = device.create_pipeline(gpu::kernel::gemm, shaders);
    auto reduce = device.create_pipeline(gpu::kernel::reduce_fp32, shaders);
    constexpr gpu::dimensions d{17, 13, 19};
    using buffer = decltype(device.allocate(4, memory::device));
    struct workspace { buffer staging, input, output; };

    gpu::workspace_pool pool(device, 2, [&] {
        return workspace{
            device.allocate(gpu::matrix_bytes(d.rows, d.inner), memory::upload),
            device.allocate(gpu::matrix_bytes(d.rows, d.inner), memory::device),
            device.allocate(gpu::matrix_bytes(d.rows, d.cols), memory::device)};
    });

    std::vector<float> a(d.rows * d.inner), b(d.inner * d.cols);
    for (unsigned i = 0; i < b.size(); ++i) b[i] = float(int(i % 11) - 5);
    auto hb = device.allocate(b.size() * sizeof(float), memory::upload);
    hb.write(std::as_bytes(std::span(b)));
    auto db = device.allocate(hb.size(), memory::device);
    auto total = device.allocate(sizeof(float), memory::device);
    auto read_total = device.allocate(total.size(), memory::readback);
    auto read_a = device.allocate(gpu::matrix_bytes(d.rows, d.cols), memory::readback);
    auto read_b = device.allocate(read_a.size(), memory::readback);
    auto read_reuse = device.allocate(read_a.size(), memory::readback);
    device.begin();
    device.copy(hb, db);
    device.submit();

    const auto prepare = [&](workspace& w, unsigned seed) {
        for (unsigned i = 0; i < a.size(); ++i)
            a[i] = float(int((i + seed) % 7) - 3);
        w.staging.write(std::as_bytes(std::span(a)));
        std::vector<float> expected(d.rows * d.cols);
        for (unsigned row = 0; row < d.rows; ++row)
            for (unsigned col = 0; col < d.cols; ++col)
                for (unsigned k = 0; k < d.inner; ++k)
                    expected[row * d.cols + col] += a[row * d.inner + k] * b[k * d.cols + col];
        return expected;
    };
    const auto record = [&](workspace& w) {
        device.copy(w.staging, w.input);
        gpu::gemm(device, gemm, d, w.input, db, w.output);
    };
    const auto verify = [](buffer& readback, const std::vector<float>& expected) {
        std::vector<float> actual(expected.size());
        readback.read(std::as_writable_bytes(std::span(actual)));
        if (actual != expected) throw std::runtime_error("workspace reuse numerical mismatch");
    };

    for (unsigned pass = 0; pass < 4; ++pass) {
        auto* first = pool.try_acquire();
        auto* second = pool.try_acquire();
        if (!first || !second || first == second || pool.try_acquire())
            throw std::runtime_error("workspace ownership or capacity mismatch");
        const auto expected_a = prepare(*first, pass);
        const auto expected_b = prepare(*second, pass + 2);

        device.begin();
        record(*first);
        const auto s1 = device.submit_async();

        device.begin();
        record(*second);
        device.copy(second->output, read_b);
        const auto s2 = device.submit_async();
        pool.retire(*second, s2);

        // The first workspace remains leased through its later consumer,
        // not merely through the batch that first produces its result.
        device.begin();
        gpu::reduce_blocks_32(device, reduce, d.rows * d.cols, 256, first->output, total);
        device.copy(first->output, read_a);
        device.copy(total, read_total);
        const auto s3 = device.submit_async();
        pool.retire(*first, s3);

        auto* reused = pool.try_acquire();
        if (!reused) {
            device.wait(s2);
            reused = pool.try_acquire();
        }
        if (reused != second || !device.ready(s2)) {
            device.wait(s3);
            throw std::runtime_error("workspace reclaimed before final use or out of queue order");
        }
        // Reuse the earlier retired allocation without waiting for the later
        // retirement. There is a completed recording context available.
        const auto expected_reuse = prepare(*reused, pass + 4);
        device.begin();
        record(*reused);
        device.copy(reused->output, read_reuse);
        const auto s4 = device.submit_async();
        pool.retire(*reused, s4);

        device.wait(s4);
        if (!device.ready(s1) || !device.ready(s3))
            throw std::runtime_error("workspace completion mismatch");
        verify(read_a, expected_a);
        verify(read_b, expected_b);
        verify(read_reuse, expected_reuse);
        std::array<float, 1> observed{};
        read_total.read(std::as_writable_bytes(std::span(observed)));
        float sum = 0;
        for (auto v : expected_a) sum += v;
        if (observed[0] != sum) throw std::runtime_error("workspace final consumer mismatch");
    }
    // An unused checkout can be returned without inventing a submission.
    auto* unused = pool.try_acquire();
    if (!unused) throw std::runtime_error("completed workspace unavailable");
    pool.retire(*unused, 0);
    std::cout << "Completion-aware workspace pool: two resident workspaces, 16 batches, exact reuse and final-use ordering\n";
}
}

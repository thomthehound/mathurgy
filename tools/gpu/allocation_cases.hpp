#pragma once
#include "gemm_cases.hpp"
#include <mathurgy/gpu/reduction.hpp>
#include <utility>

namespace mathurgy::qualification {

template<class Device, class Pipeline>
void qualify_allocation_group(Device& device, Pipeline& contraction, Pipeline& reduce, Pipeline& fill) {
    using gpu::memory;
    constexpr gpu::dimensions d{17, 13, 19};
    const std::array sizes{gpu::matrix_bytes(d.rows, d.inner),
        gpu::matrix_bytes(d.inner, d.cols), gpu::matrix_bytes(d.rows, d.cols),
        sizeof(float), std::size_t{4}};
    auto storage = device.allocate_group(sizes);
    if (storage.size() != sizes.size()) throw std::runtime_error("allocation group count mismatch");
    // The returned buffers retain heap ownership independently of the group container.
    auto a = std::move(storage[0]);
    auto b = std::move(storage[1]);
    auto c = std::move(storage[2]);
    auto total = std::move(storage[3]);
    storage.clear();
    std::vector<float> av(d.rows * d.inner), bv(d.inner * d.cols), expected(d.rows * d.cols);
    for (unsigned i = 0; i < av.size(); ++i) av[i] = float(int(i % 7) - 3);
    for (unsigned i = 0; i < bv.size(); ++i) bv[i] = float(int(i % 11) - 5);
    float sum = 0;
    for (unsigned row = 0; row < d.rows; ++row)
        for (unsigned col = 0; col < d.cols; ++col) {
            for (unsigned k = 0; k < d.inner; ++k)
                expected[row * d.cols + col] += av[row * d.inner + k] * bv[k * d.cols + col];
            sum += expected[row * d.cols + col];
        }
    const auto stage = [&](const auto& values) {
        const auto bytes = std::as_bytes(std::span(values));
        auto result = device.allocate(bytes.size(), memory::upload);
        result.write(bytes);
        return result;
    };
    auto ha = stage(av), hb = stage(bv);
    auto ra = device.allocate(a.size(), memory::readback);
    auto rb = device.allocate(b.size(), memory::readback);
    auto rc = device.allocate(c.size(), memory::readback);
    auto rt = device.allocate(total.size(), memory::readback);
    gpu::sum32 reduction(device, d.rows * d.cols);
    device.begin();
    device.copy(ha, a); device.copy(hb, b);
    gpu::gemm(device, contraction, d, a, b, c);
    reduction.record(reduce, fill, c, total);
    const auto submitted = device.submit_async();
    device.wait(submitted);
    device.begin();
    device.copy(a, ra); device.copy(b, rb); device.copy(c, rc); device.copy(total, rt);
    device.submit();
    std::vector<float> actual_a(av.size()), actual_b(bv.size()), actual_c(expected.size());
    std::array<float, 1> observed{};
    ra.read(std::as_writable_bytes(std::span(actual_a)));
    rb.read(std::as_writable_bytes(std::span(actual_b)));
    rc.read(std::as_writable_bytes(std::span(actual_c)));
    rt.read(std::as_writable_bytes(std::span(observed)));
    if (actual_a != av || actual_b != bv || actual_c != expected || observed[0] != sum)
        throw std::runtime_error("native allocation group numerical mismatch");
    std::cout << "Native allocation group: independent buffers, exact GEMM/reduction and input preservation\n";
}
}

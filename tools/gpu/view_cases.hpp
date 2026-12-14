#pragma once
#include "gemm_cases.hpp"
#include <mathurgy/gpu/view.hpp>
#include <mathurgy/gpu/reduction.hpp>

namespace mathurgy::qualification {

template<class Device, class Pipeline>
void qualify_views(Device& device, Pipeline& contraction, Pipeline& reduce, Pipeline& dot) {
    using gpu::memory;
    constexpr gpu::dimensions d{17, 33, 19};
    const auto align = device.storage_alignment() / sizeof(float);
    const auto round = [&](std::size_t n) { return (n + align - 1) / align * align; };
    const auto a_start = align, b_start = round(a_start + d.rows * d.inner);
    const auto total_start = round(b_start + d.inner * d.cols);
    const auto dot_start = round(total_start + 1);
    const auto c_start = align;
    constexpr float poison = -12345.0f;
    std::vector<float> input(dot_start + align + 1, poison),
                       output(c_start + d.rows * d.cols + align, poison);
    auto expected_input = input, expected_output = output;
    std::vector<float> a(d.rows * d.inner), b(d.inner * d.cols);
    for (unsigned i = 0; i < a.size(); ++i) a[i] = float(int(i % 7) - 3);
    for (unsigned i = 0; i < b.size(); ++i) b[i] = float(int(i % 11) - 5);
    std::copy(a.begin(), a.end(), expected_input.begin() + a_start);
    std::copy(b.begin(), b.end(), expected_input.begin() + b_start);
    float sum = 0, squares = 0;
    for (unsigned row = 0; row < d.rows; ++row)
        for (unsigned col = 0; col < d.cols; ++col) {
            float value = 0;
            for (unsigned k = 0; k < d.inner; ++k)
                value += a[row * d.inner + k] * b[k * d.cols + col];
            expected_output[c_start + row * d.cols + col] = value;
            sum += value;
            squares += value * value;
        }
    expected_input[total_start] = sum;
    expected_input[dot_start] = squares;
    const auto stage = [&](const auto& values) {
        auto bytes = std::as_bytes(std::span(values));
        auto buffer = device.allocate(bytes.size(), memory::upload);
        buffer.write(bytes);
        return buffer;
    };
    std::vector<float> packed = a;
    packed.insert(packed.end(), b.begin(), b.end());
    auto hi = stage(input), ho = stage(output), source = stage(packed);
    auto arena = device.allocate(hi.size(), memory::device);
    auto result = device.allocate(ho.size(), memory::device);
    auto ri = device.allocate(hi.size(), memory::readback);
    auto ro = device.allocate(ho.size(), memory::readback);
    const auto av = gpu::view<float>(arena, a_start, a.size());
    const auto bv = gpu::view<float>(arena, b_start, b.size());
    const auto cv = gpu::view<float>(result, 0, output.size()).subview(c_start, d.rows * d.cols);
    const auto total = gpu::view<float>(arena, total_start, 1);
    const auto product = gpu::view<float>(arena, dot_start, 1);
    gpu::sum32 reduction(device, d.rows * d.cols);
    const auto empty = av.subview(av.size(), 0);

    for (unsigned pass = 0; pass < 2; ++pass) {
        device.begin();
        device.copy(hi, arena); device.copy(ho, result);
        device.copy(gpu::view<float>(source, 0, a.size()).bytes(), av.bytes());
        device.copy(gpu::view<float>(source, a.size(), b.size()).bytes(), bv.bytes());
        device.copy(gpu::buffer_range(source, 0, 0), empty.bytes());
        gpu::gemm(device, contraction,
            gpu::matrix<float>(arena, {d.rows, d.inner}, a_start),
            gpu::matrix<float>(arena, {d.inner, d.cols}, b_start),
            gpu::matrix<float>(result, {d.rows, d.cols}, c_start));
        reduction.record(reduce, cv, total);
        reduction.record_dot(dot, reduce, cv, cv, product);
        device.copy(arena, ri); device.copy(result, ro);
        device.submit();
        ri.read(std::as_writable_bytes(std::span(input)));
        ro.read(std::as_writable_bytes(std::span(output)));
        if (input != expected_input || output != expected_output)
            throw std::runtime_error("resident view composition or guard region mismatch");
    }

    bool rejected = false;
    try { (void)av.subview(av.size(), 1); }
    catch (const std::out_of_range&) { rejected = true; }
    if (!rejected) throw std::runtime_error("out-of-range typed subview accepted");
    // Equal element counts do not imply compatible matrix shapes.
    const auto ma = gpu::matrix<float>(arena, {d.rows, d.inner}, a_start);
    const auto mb = gpu::matrix<float>(arena, {d.inner, d.cols}, b_start);
    const auto mc = gpu::matrix<float>(result, {d.rows, d.cols}, c_start);
    rejected = false;
    try { gpu::gemm(device, contraction, ma,
              gpu::matrix<float>(arena, {d.cols, d.inner}, b_start), mc); }
    catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) throw std::runtime_error("incompatible GEMM shape accepted");
    rejected = false;
    try { gpu::gemm(device, contraction,
              gpu::matrix<float>(arena, {d.rows, d.inner, d.inner + 1}, a_start), mb, mc); }
    catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) throw std::runtime_error("pitched GEMM input accepted");
    std::cout << "Resident typed views: partial copies, shared input allocation, dependent GEMM/sum/dot, exact guards\n";
}
}

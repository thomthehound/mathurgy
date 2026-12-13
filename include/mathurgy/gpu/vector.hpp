#pragma once
#include <mathurgy/gpu/runtime.hpp>
#include <mathurgy/gpu/view.hpp>
#include <bit>
#include <stdexcept>

namespace mathurgy::gpu {

// Ordinary FP32 linear combinations permit contraction of multiply/add.
// Finite normal or zero inputs, without overflow or nonzero subnormal
// intermediates. The in-place form reads y through its exclusive UAV binding.
template<class Device, class Pipeline, class Buffer>
void axpby(Device& device, Pipeline& pipeline, float alpha, buffer_view<float, Buffer> x,
           float beta, buffer_view<float, Buffer> y, buffer_view<float, Buffer> output) {
    const auto n = x.size();
    if (y.size() != n || output.size() != n || n > 65535u * 256)
        throw std::invalid_argument("invalid vector extent");
    if (!n) return;
    const auto count = static_cast<std::uint32_t>(n);
    const buffer_range<Buffer> reads[]{x.bytes(), y.bytes()}, writes[]{output.bytes()};
    device.dispatch(pipeline, {(count + 255) / 256}, reads, writes,
                    {count, std::bit_cast<std::uint32_t>(alpha), std::bit_cast<std::uint32_t>(beta), 0});
}

template<class Device, class Pipeline, class Buffer>
void axpby_inplace(Device& device, Pipeline& pipeline, float alpha, buffer_view<float, Buffer> x,
                   float beta, buffer_view<float, Buffer> y) {
    const auto n = x.size();
    if (y.size() != n || n > 65535u * 256)
        throw std::invalid_argument("invalid vector extent");
    if (!n) return;
    const auto count = static_cast<std::uint32_t>(n);
    const buffer_range<Buffer> reads[]{x.bytes()}, writes[]{y.bytes()};
    device.dispatch(pipeline, {(count + 255) / 256}, reads, writes,
                    {count, std::bit_cast<std::uint32_t>(alpha), std::bit_cast<std::uint32_t>(beta), 0});
}

// Resident coefficients are single-element FP32 views. They may be outputs of
// earlier numerical operations in the same recording or ordered queue.
template<class Device, class Pipeline, class Buffer>
void axpby(Device& device, Pipeline& pipeline, buffer_view<float, Buffer> alpha,
           buffer_view<float, Buffer> x, buffer_view<float, Buffer> beta,
           buffer_view<float, Buffer> y, buffer_view<float, Buffer> output) {
    const auto n = x.size();
    if (alpha.size() != 1 || beta.size() != 1 ||
        y.size() != n || output.size() != n || n > 65535u * 256)
        throw std::invalid_argument("invalid resident vector extent");
    if (!n) return;
    const auto count = static_cast<std::uint32_t>(n);
    const buffer_range<Buffer> reads[]{x.bytes(), y.bytes(), alpha.bytes(), beta.bytes()},
        writes[]{output.bytes()};
    device.dispatch(pipeline, {(count + 255) / 256}, reads, writes, {count, 0, 0, 0});
}

template<class Device, class Pipeline, class Buffer>
void axpby_inplace(Device& device, Pipeline& pipeline, buffer_view<float, Buffer> alpha,
                   buffer_view<float, Buffer> x, buffer_view<float, Buffer> beta,
                   buffer_view<float, Buffer> y) {
    const auto n = x.size();
    if (alpha.size() != 1 || beta.size() != 1 || y.size() != n || n > 65535u * 256)
        throw std::invalid_argument("invalid resident vector extent");
    if (!n) return;
    const auto count = static_cast<std::uint32_t>(n);
    const buffer_range<Buffer> reads[]{x.bytes(), alpha.bytes(), beta.bytes()}, writes[]{y.bytes()};
    device.dispatch(pipeline, {(count + 255) / 256}, reads, writes, {count, 0, 0, 0});
}
}

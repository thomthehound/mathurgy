#pragma once
#include <mathurgy/core/complex.hpp>
#include <mathurgy/gpu/runtime.hpp>
#include <mathurgy/gpu/view.hpp>
#include <bit>
#include <stdexcept>

namespace mathurgy::gpu {
namespace detail {

template<class Device, class Pipeline, class Buffer>
void complex_binary(Device& device, Pipeline& pipeline, buffer_view<complex32, Buffer> x,
                    buffer_view<complex32, Buffer> y, buffer_view<complex32, Buffer> output) {
    const auto n = x.size();
    if (y.size() != n || output.size() != n || n > 65535u * 256)
        throw std::invalid_argument("invalid complex vector extent");
    if (!n) return;
    const auto count = static_cast<std::uint32_t>(n);
    const buffer_range<Buffer> reads[]{x.bytes(), y.bytes()}, writes[]{output.bytes()};
    device.dispatch(pipeline, {(count + 255) / 256}, reads, writes, {count, 0, 0, 0});
}

template<class Device, class Pipeline, class Buffer>
void complex_unary(Device& device, Pipeline& pipeline, complex32 factor,
                   buffer_view<complex32, Buffer> x, buffer_view<complex32, Buffer> output) {
    const auto n = x.size();
    if (output.size() != n || n > 65535u * 256)
        throw std::invalid_argument("invalid complex vector extent");
    if (!n) return;
    const auto count = static_cast<std::uint32_t>(n);
    const buffer_range<Buffer> reads[]{x.bytes()}, writes[]{output.bytes()};
    device.dispatch(pipeline, {(count + 255) / 256}, reads, writes,
                    {count, std::bit_cast<std::uint32_t>(factor.real),
                     std::bit_cast<std::uint32_t>(factor.imag), 0});
}
}

// Ordinary componentwise FP32 arithmetic with contraction permitted.
// Inputs and intermediates are finite normal or zero; writable bindings
// are exclusive. Empty vectors record no work. Each pipeline selects
// the corresponding complex operation.
template<class Device, class Pipeline, class Buffer>
void add(Device& device, Pipeline& pipeline, buffer_view<complex32, Buffer> x,
         buffer_view<complex32, Buffer> y, buffer_view<complex32, Buffer> output) {
    detail::complex_binary(device, pipeline, x, y, output);
}

template<class Device, class Pipeline, class Buffer>
void subtract(Device& device, Pipeline& pipeline, buffer_view<complex32, Buffer> x,
              buffer_view<complex32, Buffer> y, buffer_view<complex32, Buffer> output) {
    detail::complex_binary(device, pipeline, x, y, output);
}

template<class Device, class Pipeline, class Buffer>
void multiply(Device& device, Pipeline& pipeline, buffer_view<complex32, Buffer> x,
              buffer_view<complex32, Buffer> y, buffer_view<complex32, Buffer> output) {
    detail::complex_binary(device, pipeline, x, y, output);
}

template<class Device, class Pipeline, class Buffer>
void conjugate(Device& device, Pipeline& pipeline, buffer_view<complex32, Buffer> x,
               buffer_view<complex32, Buffer> output) {
    detail::complex_unary(device, pipeline, {}, x, output);
}

template<class Device, class Pipeline, class Buffer>
void scale(Device& device, Pipeline& pipeline, float factor, buffer_view<complex32, Buffer> x,
           buffer_view<complex32, Buffer> output) {
    detail::complex_unary(device, pipeline, {factor, 0.f}, x, output);
}

template<class Device, class Pipeline, class Buffer>
void scale(Device& device, Pipeline& pipeline, complex32 factor, buffer_view<complex32, Buffer> x,
           buffer_view<complex32, Buffer> output) {
    detail::complex_unary(device, pipeline, factor, x, output);
}

}

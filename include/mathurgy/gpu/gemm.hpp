#pragma once
#include <mathurgy/gpu/runtime.hpp>
#include <mathurgy/gpu/matrix.hpp>
#include <mathurgy/gpu/view.hpp>

namespace mathurgy::gpu {
struct dimensions {
    std::uint32_t rows, cols, inner, padding = 0;
};
static_assert(sizeof(dimensions) == 16);

// Both targets support at least 65535 groups per dispatch dimension.
constexpr bool valid_dispatch(dimensions d, unsigned tile) {
    return d.rows && d.cols && d.inner &&
           d.rows <= 65535u * tile && d.cols <= 65535u * tile && d.inner <= UINT32_MAX - 15;
}


template<class Buffer>
void validate_gemm(dimensions d, unsigned tile, const Buffer& a, const Buffer& b, const Buffer& c) {
    if (!valid_dispatch(d, tile) || a.size() != matrix_bytes(d.rows, d.inner) ||
        b.size() != matrix_bytes(d.inner, d.cols) || c.size() != matrix_bytes(d.rows, d.cols))
        throw std::invalid_argument("invalid contraction dimensions");
}

template<class Device, class Pipeline, class Buffer>
void gemm(Device& device, Pipeline& pipeline, dimensions d, buffer_view<float, Buffer> a,
          buffer_view<float, Buffer> b, buffer_view<float, Buffer> c) {
    const auto ar = a.bytes(), br = b.bytes(), cr = c.bytes();
    validate_gemm(d, Device::gemm_tile, ar, br, cr);
    const buffer_range<Buffer> reads[]{ar, br}, writes[]{cr};
    device.dispatch(pipeline, {(d.cols + Device::gemm_tile - 1) / Device::gemm_tile,
                               (d.rows + Device::gemm_tile - 1) / Device::gemm_tile}, reads, writes,
                    {d.rows, d.cols, d.inner, 0});
}

template<class Device, class Pipeline, class Buffer>
void gemm(Device& device, Pipeline& pipeline, dimensions d, Buffer& a, Buffer& b, Buffer& c) {
    validate_gemm(d, Device::gemm_tile, a, b, c);
    Buffer* reads[]{&a, &b};
    Buffer* writes[]{&c};
    device.dispatch(pipeline, {(d.cols + Device::gemm_tile - 1) / Device::gemm_tile,
                               (d.rows + Device::gemm_tile - 1) / Device::gemm_tile}, reads, writes,
                    {d.rows, d.cols, d.inner, 0});
}
}

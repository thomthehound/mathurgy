#pragma once
#include <mathurgy/gpu/runtime.hpp>
#include <mathurgy/gpu/matrix.hpp>
#include <bit>
#include <cmath>

namespace mathurgy::gpu {

// Row-major FP32 population-variance normalization, without affine parameters.
template<class Device, class Pipeline, class Buffer>
void layer_norm(Device& device, Pipeline& pipeline, std::uint32_t rows, std::uint32_t cols,
                float epsilon, Buffer& input, Buffer& output) {
    if (!rows || rows > 65535 || !cols || cols > UINT32_MAX - 127 ||
        !std::isfinite(epsilon) || epsilon <= 0 ||
        input.size() != matrix_bytes(rows, cols) || output.size() != input.size())
        throw std::invalid_argument("invalid layer normalization dimensions or epsilon");
    Buffer* reads[]{&input};
    Buffer* writes[]{&output};
    device.dispatch(pipeline, {rows}, reads, writes,
                    {rows, cols, std::bit_cast<std::uint32_t>(epsilon), 0});
}

template<class Device, class Pipeline, class Buffer>
void affine_layer_norm(Device& device, Pipeline& pipeline, std::uint32_t rows, std::uint32_t cols,
                       float epsilon, Buffer& input, Buffer& gamma, Buffer& beta, Buffer& output) {
    if (!rows || rows > 65535 || !cols || cols > UINT32_MAX - 127 ||
        !std::isfinite(epsilon) || epsilon <= 0 ||
        input.size() != matrix_bytes(rows, cols) || output.size() != input.size() ||
        gamma.size() != matrix_bytes(1, cols) || beta.size() != gamma.size())
        throw std::invalid_argument("invalid affine normalization dimensions or epsilon");
    Buffer* reads[]{&input, &gamma, &beta};
    Buffer* writes[]{&output};
    device.dispatch(pipeline, {rows}, reads, writes,
                    {rows, cols, std::bit_cast<std::uint32_t>(epsilon), 0});
}
}

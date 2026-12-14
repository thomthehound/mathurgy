#pragma once
#include <mathurgy/gpu/gemm.hpp>

namespace mathurgy::gpu {

enum class activation : std::uint32_t { identity, silu, gelu, tanh };

// These kernels operate on finite FP32 row-major matrices.
template<class Device, class Pipeline, class Buffer>
void bias_activation(Device& device, Pipeline& pipeline, std::uint32_t rows, std::uint32_t cols,
                     activation op, Buffer& input, Buffer& bias, Buffer& output) {
    if (!rows || rows > 65535 || !cols || cols > 65535u * 128 ||
        op > activation::tanh || input.size() != matrix_bytes(rows, cols) ||
        output.size() != input.size() || bias.size() != matrix_bytes(1, cols))
        throw std::invalid_argument("invalid bias activation dimensions or operation");
    Buffer* reads[]{&input, &bias};
    Buffer* writes[]{&output};
    device.dispatch(pipeline, {(cols + 127) / 128, rows}, reads, writes,
                    {rows, cols, static_cast<std::uint32_t>(op), 0});
}

template<class Device, class Pipeline, class Buffer>
void bias_residual(Device& device, Pipeline& pipeline, std::uint32_t rows, std::uint32_t cols,
                   Buffer& input, Buffer& bias, Buffer& residual, Buffer& output) {
    if (!rows || rows > 65535 || !cols || cols > 65535u * 128 ||
        input.size() != matrix_bytes(rows, cols) || residual.size() != input.size() ||
        output.size() != input.size() || bias.size() != matrix_bytes(1, cols))
        throw std::invalid_argument("invalid bias residual dimensions");
    Buffer* reads[]{&input, &bias, &residual};
    Buffer* writes[]{&output};
    device.dispatch(pipeline, {(cols + 127) / 128, rows}, reads, writes, {rows, cols, 0, 0});
}

template<class Device, class Pipeline, class Buffer>
void gemm_activation(Device& device, Pipeline& pipeline, dimensions d, activation op,
                     Buffer& a, Buffer& b, Buffer& bias, Buffer& output) {
    validate_gemm(d, Device::gemm_tile, a, b, output);
    if (op > activation::tanh || bias.size() != matrix_bytes(1, d.cols))
        throw std::invalid_argument("invalid contraction epilogue");
    Buffer* reads[]{&a, &b, &bias};
    Buffer* writes[]{&output};
    device.dispatch(pipeline, {(d.cols + Device::gemm_tile - 1) / Device::gemm_tile,
                               (d.rows + Device::gemm_tile - 1) / Device::gemm_tile}, reads, writes,
                    {d.rows, d.cols, d.inner, static_cast<std::uint32_t>(op)});
}

template<class Device, class Pipeline, class Buffer>
void gemm_residual(Device& device, Pipeline& pipeline, dimensions d, Buffer& a, Buffer& b,
                   Buffer& bias, Buffer& residual, Buffer& output) {
    validate_gemm(d, Device::gemm_tile, a, b, output);
    if (bias.size() != matrix_bytes(1, d.cols) || residual.size() != output.size())
        throw std::invalid_argument("invalid contraction residual");
    Buffer* reads[]{&a, &b, &bias, &residual};
    Buffer* writes[]{&output};
    device.dispatch(pipeline, {(d.cols + Device::gemm_tile - 1) / Device::gemm_tile,
                               (d.rows + Device::gemm_tile - 1) / Device::gemm_tile}, reads, writes,
                    {d.rows, d.cols, d.inner, 0});
}

template<class Device, class Pipeline, class Buffer>
void gemm_three(Device& device, Pipeline& pipeline, std::uint32_t rows, std::uint32_t inner,
                activation op, Buffer& a, Buffer& b, Buffer& bias, Buffer& output) {
    if (!rows || rows > 65535u * 4 || !inner || inner > UINT32_MAX - 31 ||
        op > activation::tanh || a.size() != matrix_bytes(rows, inner) ||
        b.size() != matrix_bytes(inner, 3) || bias.size() != matrix_bytes(1, 3) ||
        output.size() != matrix_bytes(rows, 3))
        throw std::invalid_argument("invalid three-column contraction");
    Buffer* reads[]{&a, &b, &bias};
    Buffer* writes[]{&output};
    device.dispatch(pipeline, {(rows + 3) / 4}, reads, writes,
                    {rows, 3, inner, static_cast<std::uint32_t>(op)});
}

template<class Device, class Pipeline, class Buffer>
void gemv_activation(Device& device, Pipeline& pipeline, std::uint32_t inner, std::uint32_t cols,
                     activation op, Buffer& a, Buffer& b, Buffer& bias, Buffer& output) {
    if (!inner || inner > UINT32_MAX - 7 || !cols || cols > 65535u * 32 ||
        op > activation::tanh || a.size() != matrix_bytes(1, inner) ||
        b.size() != matrix_bytes(inner, cols) || bias.size() != matrix_bytes(1, cols) ||
        output.size() != bias.size())
        throw std::invalid_argument("invalid vector contraction");
    Buffer* reads[]{&a, &b, &bias};
    Buffer* writes[]{&output};
    device.dispatch(pipeline, {(cols + 31) / 32}, reads, writes,
                    {1, cols, inner, static_cast<std::uint32_t>(op)});
}
}

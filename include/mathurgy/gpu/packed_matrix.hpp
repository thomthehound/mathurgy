#pragma once
#include <mathurgy/gpu/gemm.hpp>

namespace mathurgy::gpu {

enum class cooperative_geometry { single, blocked };

// Packed matrices have row-major storage, with explicit zero-padded extents.
// The current conversion contract covers finite values rounding to normal FP16 or zero;
// full exceptional-value and subnormal semantics require separate qualification.
template<class Device, class Pipeline, class Buffer>
void pack_fp16(Device& device, Pipeline& pipeline, unsigned rows, unsigned cols,
               unsigned padded_rows, unsigned padded_cols, Buffer& input, Buffer& output) {
    if (!rows || !cols || padded_rows < rows || padded_cols < cols ||
        padded_rows % 16 || padded_cols % 16 || padded_rows > 65535u * 4 ||
        padded_cols > 65535u * 64 || input.size() != matrix_bytes(rows, cols) ||
        output.size() != matrix_bytes(padded_rows, padded_cols) / 2)
        throw std::invalid_argument("invalid FP16 packing dimensions");
    Buffer* reads[]{&input};
    Buffer* writes[]{&output};
    device.dispatch(pipeline, {(padded_cols + 63) / 64, (padded_rows + 3) / 4}, reads, writes,
                    {rows, cols, padded_rows, padded_cols});
}

// Pipeline geometry and operand/accumulator representation must match the dispatch.
template<class Device, class Pipeline, class Buffer>
void cooperative_fp16(Device& device, Pipeline& pipeline, dimensions d,
                      cooperative_geometry geometry, Buffer& a, Buffer& b, Buffer& c) {
    const unsigned alignment = geometry == cooperative_geometry::blocked ? 32 : 16;
    const unsigned tile = geometry == cooperative_geometry::blocked ? 64 : 16;
    if (!valid_dispatch(d, tile) || d.rows % alignment || d.cols % alignment || d.inner % 16 ||
        a.size() != matrix_bytes(d.rows, d.inner) / 2 ||
        b.size() != matrix_bytes(d.inner, d.cols) / 2 ||
        c.size() != matrix_bytes(d.rows, d.cols))
        throw std::invalid_argument("invalid cooperative FP16 contraction dimensions");
    Buffer* reads[]{&a, &b};
    Buffer* writes[]{&c};
    device.dispatch(pipeline, {(d.cols + tile - 1) / tile, (d.rows + tile - 1) / tile}, reads, writes,
                    {d.rows, d.cols, d.inner, 0});
}

template<class Device, class Pipeline, class Buffer>
void crop_fp32(Device& device, Pipeline& pipeline, unsigned rows, unsigned cols,
               unsigned padded_rows, unsigned padded_cols, Buffer& input, Buffer& output) {
    if (!rows || !cols || rows > padded_rows || cols > padded_cols ||
        rows > 65535u * 4 || cols > 65535u * 32 ||
        input.size() != matrix_bytes(padded_rows, padded_cols) ||
        output.size() != matrix_bytes(rows, cols))
        throw std::invalid_argument("invalid FP32 crop dimensions");
    Buffer* reads[]{&input};
    Buffer* writes[]{&output};
    device.dispatch(pipeline, {(cols + 31) / 32, (rows + 3) / 4}, reads, writes,
                    {rows, cols, padded_rows, padded_cols});
}
}

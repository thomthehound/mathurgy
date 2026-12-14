#pragma once
#include <mathurgy/gpu/runtime.hpp>
#include <mathurgy/gpu/matrix.hpp>
#include <mathurgy/gpu/fill.hpp>
#include <mathurgy/gpu/matrix_ops.hpp>
#include <mathurgy/gpu/kernels.hpp>
#include <filesystem>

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

template<class Pipeline, unsigned Tile = 32>
struct gemm_pipelines {
    static_assert(Tile == 32 || Tile == 64);
    Pipeline compact, strided;
    Pipeline& fill;
};

template<unsigned Tile = 32, class Device, class Pipeline>
auto make_gemm_pipelines(Device& device, const std::filesystem::path& shaders, Pipeline& fill) {
    constexpr auto compact = Tile == 64 ? kernel::gemm_blocked : kernel::gemm;
    constexpr auto strided = Tile == 64 ? kernel::gemm_blocked_strided : kernel::gemm_strided;
    static_assert(specification(compact).dxil_tile == Tile && specification(compact).spirv_tile == Tile &&
                  specification(strided).dxil_tile == Tile && specification(strided).spirv_tile == Tile);
    return gemm_pipelines<Pipeline, Tile>{device.create_pipeline(compact, shaders),
                                          device.create_pipeline(strided, shaders), fill};
}

// Adjoint and transpose coincide for real operands.
enum class matrix_op { none, transpose, adjoint };

// C = op(A)*op(B), directly over row-major physical storage. Transposition
// changes indexing, not storage. Compact untransposed operands select the
// compact kernel; other layouts use the same tiled algorithm with strides.
// The pipeline collection fixes the output tile geometry at creation.
template<class Device, class Pipeline, unsigned Tile, class Buffer>
void gemm(Device& device, gemm_pipelines<Pipeline, Tile>& pipelines, matrix_view<float, Buffer> a,
          matrix_view<float, Buffer> b, matrix_view<float, Buffer> c,
          matrix_op op_a = matrix_op::none, matrix_op op_b = matrix_op::none) {
    const auto al = a.layout(), bl = b.layout(), cl = c.layout();
    const bool ta = op_a != matrix_op::none, tb = op_b != matrix_op::none;
    const auto m = ta ? al.cols : al.rows, k = ta ? al.rows : al.cols;
    const auto n = tb ? bl.rows : bl.cols;
    if (k != (tb ? bl.cols : bl.rows) || cl.rows != m || cl.cols != n ||
        m > UINT32_MAX || n > UINT32_MAX || k > UINT32_MAX)
        throw std::invalid_argument("invalid GEMM shape");
    if (!m || !n) return;
    if (!k) {
        fill32(device, pipelines.fill, c, 0.f);
        return;
    }
    const dimensions d{static_cast<std::uint32_t>(m), static_cast<std::uint32_t>(n),
                       static_cast<std::uint32_t>(k)};
    if (!valid_dispatch(d, Tile))
        throw std::invalid_argument("invalid GEMM dispatch extent");
    validate_matrix_indexing(a); validate_matrix_indexing(b); validate_matrix_indexing(c);
    const buffer_range<Buffer> reads[]{a.bytes(), b.bytes()}, writes[]{c.bytes()};
    const groups grid{(d.cols + Tile - 1) / Tile,
                      (d.rows + Tile - 1) / Tile};
    if (!ta && !tb && al.row_stride == al.cols && bl.row_stride == bl.cols && cl.row_stride == cl.cols)
        device.dispatch(pipelines.compact, grid, reads, writes, {d.rows, d.cols, d.inner, 0});
    else {
        const auto ar = static_cast<std::uint32_t>(al.row_stride);
        const auto br = static_cast<std::uint32_t>(bl.row_stride);
        device.dispatch(pipelines.strided, grid, reads, writes,
                        {d.rows, d.cols, d.inner, ta ? 1u : ar, ta ? ar : 1u,
                         tb ? 1u : br, tb ? br : 1u, static_cast<std::uint32_t>(cl.row_stride)});
    }
}

// y = op(A)*x, using the ordinary FP32 dot-product contract. No
// materialized transpose, temporary matrix or intermediate result. Indirect
// packets select the full output grid (16 columns per group for a transposed
// matrix with pitch > 1, otherwise one output per group), the fill grid for
// zero inner, or zero X groups.
template<class Device, class Pipeline, class Buffer>
void gemv(Device& device, Pipeline& pipeline, Pipeline& fill,
          matrix_view<float, Buffer> a, buffer_view<float, Buffer> x,
          buffer_view<float, Buffer> y, matrix_op op = matrix_op::none,
          Buffer* arguments = nullptr) {
    const auto l = a.layout();
    const bool transpose = op != matrix_op::none;
    const auto rows = transpose ? l.cols : l.rows;
    const auto inner = transpose ? l.rows : l.cols;
    if (x.size() != inner || y.size() != rows || rows > 65535 ||
        inner > UINT32_MAX)
        throw std::invalid_argument("invalid GEMV extent");
    if (!rows) return;
    if (!inner) {
        fill32(device, fill, y, 0.f, arguments);
        return;
    }
    validate_matrix_indexing(a);
    const auto pitch = static_cast<std::uint32_t>(l.row_stride);
    const buffer_range<Buffer> reads[]{a.bytes(), x.bytes()}, writes[]{y.bytes()};
    const auto outputs = static_cast<std::uint32_t>(rows);
    const auto groups = transpose && pitch > 1 ? (outputs + 15) / 16 : outputs;
    const constants params{outputs, static_cast<std::uint32_t>(inner), transpose ? 1u : pitch,
                           transpose ? pitch : 1u};
    if (arguments) device.dispatch_indirect(pipeline, *arguments, reads, writes, params);
    else device.dispatch(pipeline, {groups}, reads, writes, params);
}

// y = A^T*x using independently scheduled 256-row tiles. Both passes
// are recorded; the caller owns the compact partial sums and their lifetime.
template<class Device, class Pipeline, class Buffer>
void gemv_transpose_split(Device& device, Pipeline& partial_pipeline, Pipeline& sum_pipeline,
                          Pipeline& fill, matrix_view<float, Buffer> a, buffer_view<float, Buffer> x,
                          buffer_view<float, Buffer> y, matrix_view<float, Buffer> partials) {
    const auto l = a.layout();
    if (x.size() != l.rows) throw std::invalid_argument("invalid split GEMV operand extent");
    detail::validate_column_partials(a, partials, y);
    if (!l.cols) return;
    if (!l.rows) {
        fill32(device, fill, y, 0.f);
        return;
    }
    const auto cols = static_cast<std::uint32_t>(l.cols);
    const buffer_range<Buffer> reads[]{a.bytes(), x.bytes()}, writes[]{partials.bytes()};
    device.dispatch(partial_pipeline, {(cols + 15) / 16, static_cast<std::uint32_t>(partials.layout().rows)}, reads, writes,
                    {cols, static_cast<std::uint32_t>(l.rows), 1u, static_cast<std::uint32_t>(l.row_stride)});
    sum_matrix(device, sum_pipeline, fill, partials, y, matrix_axis::columns);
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

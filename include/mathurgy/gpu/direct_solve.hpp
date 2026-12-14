#pragma once
#include <mathurgy/gpu/gemm.hpp>
#include <algorithm>

namespace mathurgy::gpu {

// Status contains the zero-based first invalid pivot, or no_invalid_pivot.
// The factor and RHS use independently pitched row-major storage.
inline constexpr std::uint32_t no_invalid_pivot = UINT32_MAX;
enum class triangle { lower, upper };

template<class Pipeline>
struct triangular_pipelines {
    Pipeline validate, panel, update, narrow_panel, narrow_update;
    Pipeline& fill;
};

template<class Device, class Pipeline>
auto make_triangular_pipelines(Device& device, const std::filesystem::path& shaders, Pipeline& fill) {
    return triangular_pipelines{
        device.create_pipeline(kernel::triangular_validate, shaders),
        device.create_pipeline(kernel::triangular_panel, shaders),
        device.create_pipeline(kernel::triangular_update, shaders),
        device.create_pipeline(kernel::triangular_narrow_panel, shaders),
        device.create_pipeline(kernel::triangular_narrow_update, shaders), fill};
}

template<class Pipeline, unsigned Width = 16>
struct cholesky_pipelines {
    static_assert(Width == 16 || Width == 32);
    Pipeline panel, column, update;
    Pipeline& fill;
};

template<unsigned Width = 16, class Device, class Pipeline>
auto make_cholesky_pipelines(Device& device, const std::filesystem::path& shaders, Pipeline& fill) {
    static_assert(Width == 16 || Width == 32);
    return cholesky_pipelines<Pipeline, Width>{
        device.create_pipeline(Width == 32 ? kernel::cholesky_wide_panel : kernel::cholesky_panel, shaders),
        device.create_pipeline(Width == 32 ? kernel::cholesky_wide_column : kernel::cholesky_column, shaders),
        device.create_pipeline(Width == 32 ? kernel::cholesky_wide_update : kernel::cholesky_update, shaders), fill};
}

namespace detail {

template<class Buffer>
void validate_direct_factor(matrix_view<float, Buffer> factor, buffer_view<std::uint32_t, Buffer> status) {
    const auto a = factor.layout();
    if (a.rows != a.cols || a.rows > 65535 || status.size() != 1)
        throw std::invalid_argument("invalid direct factor extent");
    validate_matrix_indexing(factor);
}

template<class Buffer>
void validate_direct_rhs(matrix_view<float, Buffer> factor, matrix_view<float, Buffer> rhs,
                         buffer_view<std::uint32_t, Buffer> status) {
    validate_direct_factor(factor, status);
    const auto b = rhs.layout();
    if (b.rows != factor.layout().rows || b.cols > 65535u*16)
        throw std::invalid_argument("invalid triangular RHS extent");
    validate_matrix_indexing(rhs);
}

// Solve one diagonal panel, then update independent remaining RHS entries.
// A failed prior operation suppresses both passes.
template<class Device, class Pipeline, class Buffer>
void record_triangular(Device& device, triangular_pipelines<Pipeline>& pipelines,
                       matrix_view<float, Buffer> factor, matrix_view<float, Buffer> rhs,
                       buffer_view<std::uint32_t, Buffer> status, triangle part, matrix_op op) {
    const auto a = factor.layout(), b = rhs.layout();
    if (!b.rows || !b.cols) return;
    const auto n = static_cast<std::uint32_t>(a.rows), columns = static_cast<std::uint32_t>(b.cols);
    const bool transposed = op == matrix_op::transpose;
    const bool forward = (part == triangle::lower) != transposed;
    const buffer_range<Buffer> reads[]{factor.bytes(), status.bytes()}, writes[]{rhs.bytes()};
    const bool narrow = columns <= 8;
    const auto panel_width = narrow ? 64u : 16u;
    auto& panel = narrow ? pipelines.narrow_panel : pipelines.panel;
    auto& update = narrow ? pipelines.narrow_update : pipelines.update;
    for (std::uint32_t done = 0; done < n;) {
        const auto width = std::min(panel_width,n-done);
        const auto first = forward ? done : n-done-width;
        const constants params{n,columns,static_cast<std::uint32_t>(a.row_stride),
                               static_cast<std::uint32_t>(b.row_stride),first,width,
                               static_cast<std::uint32_t>(transposed),static_cast<std::uint32_t>(forward)};
        device.dispatch(panel, {narrow ? columns : (columns+127)/128}, reads, writes, params);
        done += width;
        const auto remaining = n-done;
        if (remaining)
            device.dispatch(update,{narrow ? columns : (columns+15)/16,(remaining+15)/16},
                            reads,writes,params);
    }
}
}

// Solve op(T)*X=B in place. The selected triangle includes a non-unit
// diagonal. A zero or nonfinite diagonal is reported before any RHS write.
// Empty logical RHS succeeds. Ordinary FP32 arithmetic requires finite
// normal or zero inputs and representable normal or zero intermediates.
template<class Device, class Pipeline, class Buffer>
void triangular_solve(Device& device, triangular_pipelines<Pipeline>& pipelines,
                      matrix_view<float, Buffer> factor, matrix_view<float, Buffer> rhs,
                      buffer_view<std::uint32_t, Buffer> status, triangle part,
                      matrix_op op = matrix_op::none) {
    detail::validate_direct_rhs(factor,rhs,status);
    fill32(device,pipelines.fill,status,no_invalid_pivot);
    const auto a = factor.layout(), b = rhs.layout();
    if (!b.rows || !b.cols) return;
    const auto n = static_cast<std::uint32_t>(a.rows);
    const buffer_range<Buffer> reads[]{factor.bytes()}, writes[]{status.bytes()};
    device.dispatch(pipelines.validate,{(n+255)/256},reads,writes,
                    {n,static_cast<std::uint32_t>(a.row_stride),0,0});
    detail::record_triangular(device,pipelines,factor,rhs,status,part,op);
}

// In-place lower Cholesky factorization of a symmetric positive-definite
// matrix supplied through its lower triangle. The upper triangle and pitch
// padding are untouched. Failed pivots leave a partial factor; no recovery
// or regularization is performed. No global scratch is allocated.
template<class Device, class Pipeline, unsigned Width, class Buffer>
void cholesky_factor(Device& device, cholesky_pipelines<Pipeline, Width>& pipelines,
                     matrix_view<float, Buffer> factor, buffer_view<std::uint32_t, Buffer> status) {
    detail::validate_direct_factor(factor,status);
    fill32(device,pipelines.fill,status,no_invalid_pivot);
    const auto a = factor.layout();
    const auto n = static_cast<std::uint32_t>(a.rows);
    const buffer_range<Buffer> panel_writes[]{factor.bytes(),status.bytes()},
                               reads[]{status.bytes()}, writes[]{factor.bytes()};
    for (std::uint32_t first = 0; first < n; first += Width) {
        const auto width = std::min(Width,n-first), remaining = n-first-width;
        const constants params{n,static_cast<std::uint32_t>(a.row_stride),first,width};
        device.dispatch(pipelines.panel,{1},{},panel_writes,params);
        if (remaining) {
            device.dispatch(pipelines.column,{(remaining+63)/64},reads,writes,params);
            const auto tiles = (remaining+31)/32;
            device.dispatch(pipelines.update,{tiles+1,(tiles+1)/2},reads,writes,params);
        }
    }
}

// Reuse the resident factor and its status for any number of right-hand
// sides. A failed factorization leaves the RHS unchanged. The caller owns
// status publication and completion; successful factorization establishes
// the positive-diagonal contract without a second validation dispatch.
template<class Device, class Pipeline, class Buffer>
void cholesky_solve(Device& device, triangular_pipelines<Pipeline>& pipelines,
                    matrix_view<float, Buffer> factor, matrix_view<float, Buffer> rhs,
                    buffer_view<std::uint32_t, Buffer> status) {
    detail::validate_direct_rhs(factor,rhs,status);
    detail::record_triangular(device,pipelines,factor,rhs,status,triangle::lower,matrix_op::none);
    detail::record_triangular(device,pipelines,factor,rhs,status,triangle::lower,matrix_op::transpose);
}
}

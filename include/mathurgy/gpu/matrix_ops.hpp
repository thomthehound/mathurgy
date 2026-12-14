#pragma once
#include <mathurgy/gpu/fill.hpp>
#include <algorithm>

namespace mathurgy::gpu {

enum class matrix_axis { rows, columns };

// Sum along each selected row or column, directly over pitched storage.
// Empty reductions produce zero; zero output extent records no work.
template<class Device, class Pipeline, class Buffer>
void sum_matrix(Device& device, Pipeline& pipeline, Pipeline& fill,
                matrix_view<float, Buffer> source, buffer_view<float, Buffer> destination,
                matrix_axis axis) {
    const auto l = source.layout();
    const bool columns = axis == matrix_axis::columns;
    const auto n = columns ? l.cols : l.rows, k = columns ? l.rows : l.cols;
    if (n > 65535 || k > UINT32_MAX || destination.size() != n)
        throw std::invalid_argument("invalid matrix reduction extent");
    if (!n) return;
    if (!k) {
        fill32(device, fill, destination, 0.f);
        return;
    }
    validate_matrix_indexing(source);
    const auto pitch = static_cast<std::uint32_t>(l.row_stride);
    const buffer_range<Buffer> reads[]{source.bytes()}, writes[]{destination.bytes()};
    const auto outputs = static_cast<std::uint32_t>(n);
    device.dispatch(pipeline, {columns && pitch > 1 ? (outputs + 15) / 16 : outputs}, reads, writes,
                    {outputs, static_cast<std::uint32_t>(k), columns ? 1u : pitch,
                     columns ? pitch : 1u});
}

// Compact tile-major storage for an explicit split column reduction.
constexpr row_major_layout column_partials_layout(row_major_layout source) {
    return {source.rows / 256 + (source.rows % 256 != 0), source.cols};
}

namespace detail {
template<class Buffer>
void validate_column_partials(matrix_view<float, Buffer> source, matrix_view<float, Buffer> partials,
                              buffer_view<float, Buffer> destination) {
    const auto l = source.layout(), p = partials.layout(), required = column_partials_layout(l);
    if (l.cols > 65535 || required.rows > 65535 || destination.size() != l.cols ||
        p.rows != required.rows || p.cols != required.cols || p.row_stride != p.cols)
        throw std::invalid_argument("invalid split column reduction extent");
    validate_matrix_indexing(source);
}
}

// Sum columns in independently scheduled 256-row tiles, then reduce the
// compact caller-owned partial matrix. No intermediate host access.
template<class Device, class Pipeline, class Buffer>
void sum_columns_split(Device& device, Pipeline& partial_pipeline, Pipeline& sum_pipeline,
                       Pipeline& fill, matrix_view<float, Buffer> source,
                       buffer_view<float, Buffer> destination, matrix_view<float, Buffer> partials) {
    detail::validate_column_partials(source, partials, destination);
    const auto l = source.layout();
    if (!l.cols) return;
    if (!l.rows) {
        fill32(device, fill, destination, 0.f);
        return;
    }
    const auto cols = static_cast<std::uint32_t>(l.cols);
    const buffer_range<Buffer> reads[]{source.bytes()}, writes[]{partials.bytes()};
    device.dispatch(partial_pipeline, {(cols + 15) / 16, static_cast<std::uint32_t>(partials.layout().rows)},
                    reads, writes, {cols, static_cast<std::uint32_t>(l.rows), 1u,
                                    static_cast<std::uint32_t>(l.row_stride)});
    sum_matrix(device, sum_pipeline, fill, partials, destination, matrix_axis::columns);
}

template<class Device, class Pipeline, class Buffer>
void diagonal(Device& device, Pipeline& pipeline, matrix_view<float, Buffer> source,
              buffer_view<float, Buffer> destination) {
    const auto l = source.layout();
    const auto n = std::min(l.rows, l.cols);
    if (destination.size() != n || n > 65535u * 256)
        throw std::invalid_argument("invalid matrix diagonal extent");
    if (!n) return;
    validate_matrix_indexing(source);
    const auto count = static_cast<std::uint32_t>(n);
    const buffer_range<Buffer> reads[]{source.bytes()}, writes[]{destination.bytes()};
    device.dispatch(pipeline, {(count + 255) / 256}, reads, writes,
                    {count, static_cast<std::uint32_t>(l.row_stride), 0, 0});
}

// Multiply each logical row or column by its associated diagonal entry.
// The matrix is accessed exclusively through its writable binding.
template<class Device, class Pipeline, class Buffer>
void scale_diagonal(Device& device, Pipeline& pipeline, buffer_view<float, Buffer> factors,
                    matrix_view<float, Buffer> matrix, matrix_axis axis) {
    const auto l = matrix.layout();
    const bool columns = axis == matrix_axis::columns;
    if (factors.size() != (columns ? l.cols : l.rows) ||
        l.rows > 65535 || l.cols > 65535u * 128)
        throw std::invalid_argument("invalid diagonal scaling extent");
    if (!l.rows || !l.cols) return;
    validate_matrix_indexing(matrix);
    const buffer_range<Buffer> reads[]{factors.bytes()}, writes[]{matrix.bytes()};
    device.dispatch(pipeline, {static_cast<std::uint32_t>((l.cols+127)/128),
                               static_cast<std::uint32_t>(l.rows)}, reads, writes,
                    {static_cast<std::uint32_t>(l.cols), static_cast<std::uint32_t>(l.row_stride),
                     static_cast<std::uint32_t>(columns), 0});
}
}

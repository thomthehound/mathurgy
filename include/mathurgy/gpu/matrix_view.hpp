#pragma once
#include <mathurgy/core/layout.hpp>
#include <mathurgy/gpu/view.hpp>
#include <mathurgy/gpu/runtime.hpp>

namespace mathurgy::gpu {

// Borrowed positive-pitch row-major matrix. Native binding alignment applies
// to the first element; row pitch need not satisfy descriptor alignment.
template<class T, class Buffer>
class matrix_view {
    buffer_view<T, Buffer> storage;
    row_major_layout shape;

public:
    explicit matrix_view(row_major_layout layout) : shape(layout) {
        if (layout.span_size()) throw std::invalid_argument("nonempty matrix requires storage");
    }

    matrix_view(Buffer& allocation, row_major_layout layout, std::size_t first = 0)
        : storage(allocation, first, layout.span_size()), shape(layout) {}

    row_major_layout layout() const noexcept { return shape; }
    buffer_range<Buffer> bytes() const noexcept { return storage.bytes(); }
};

template<class T, class Buffer>
matrix_view<T, Buffer> matrix(Buffer& allocation, row_major_layout layout, std::size_t first = 0) {
    return {allocation, layout, first};
}

// The shader consumes 32-bit element indices. The logical shape and pitch
// are narrowed only at the GPU boundary, not in the shared layout contract.
template<class T, class Buffer>
void validate_matrix_indexing(matrix_view<T, Buffer> view) {
    if (view.bytes().size() / sizeof(T) > UINT32_MAX || view.layout().row_stride > UINT32_MAX)
        throw std::length_error("matrix exceeds shader index range");
}

// Bit-preserving copy or transpose of 32-bit elements. The selected pipeline
// matches the operation. Source and destination allocations must be distinct.
enum class layout_operation { copy, transpose };

template<class Device, class Pipeline, class T, class Buffer>
void transform_matrix_32(Device& device, Pipeline& pipeline, layout_operation operation,
                         matrix_view<T, Buffer> source, matrix_view<T, Buffer> destination) {
    static_assert(sizeof(T) == 4);
    const auto a = source.layout(), b = destination.layout();
    const bool transpose = operation == layout_operation::transpose;
    if (b.rows != (transpose ? a.cols : a.rows) || b.cols != (transpose ? a.rows : a.cols))
        throw std::invalid_argument("matrix transform shape mismatch");
    if (!a.rows || !a.cols) return;
    validate_matrix_indexing(source);
    validate_matrix_indexing(destination);
    if (a.rows > 65535u * 16 || a.cols > 65535u * 16)
        throw std::length_error("matrix transform dispatch extent");
    const buffer_range<Buffer> reads[]{source.bytes()}, writes[]{destination.bytes()};
    device.dispatch(pipeline, {static_cast<std::uint32_t>((a.cols - 1) / 16 + 1),
                               static_cast<std::uint32_t>((a.rows - 1) / 16 + 1)},
                    reads, writes, {static_cast<std::uint32_t>(a.rows),
                        static_cast<std::uint32_t>(a.cols), static_cast<std::uint32_t>(a.row_stride),
                        static_cast<std::uint32_t>(b.row_stride)});
}

// Ordinary FP32 row sums use the same numerical contract and reduction tree
// as contiguous FP32 reductions. Nonempty rows and columns are required.
template<class Device, class Pipeline, class Buffer>
void sum_matrix_rows(Device& device, Pipeline& pipeline, matrix_view<float, Buffer> source,
                     buffer_view<float, Buffer> destination) {
    const auto a = source.layout();
    if (!a.rows || !a.cols || a.rows > 65535 || destination.size() != a.rows)
        throw std::invalid_argument("invalid row reduction extent");
    validate_matrix_indexing(source);
    const buffer_range<Buffer> reads[]{source.bytes()}, writes[]{destination.bytes()};
    device.dispatch(pipeline, {static_cast<std::uint32_t>(a.rows)}, reads, writes,
                    {0, static_cast<std::uint32_t>(a.cols), static_cast<std::uint32_t>(a.row_stride), 0});
}
}

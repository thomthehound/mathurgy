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

// Transpose a population of 64-bit-element matrices stacked by rows.
// Each batch is independent; row pitches are in elements. The selected
// pipeline is matrix_transpose_64. No allocation or implicit permutation.
template<class Device, class Pipeline, class T, class Buffer>
void transpose_matrices_64(Device& device, Pipeline& pipeline,
                           matrix_view<T,Buffer> source, matrix_view<T,Buffer> destination,
                           std::uint32_t batches) {
    static_assert(sizeof(T)==8);
    const auto a=source.layout(), b=destination.layout();
    if (!batches) {
        if (a.rows || b.rows) throw std::invalid_argument("empty transpose population has rows");
        return;
    }
    if (a.rows%batches || b.rows%batches ||
        a.rows/batches!=b.cols || b.rows/batches!=a.cols)
        throw std::invalid_argument("batched transpose shape mismatch");
    if (!a.rows || !a.cols) return;
    const auto rows=a.rows/batches, cols=a.cols;
    if (batches>65535 || rows>65535u*16 || cols>65535u*16)
        throw std::length_error("batched transpose dispatch extent");
    validate_matrix_indexing(source);
    validate_matrix_indexing(destination);
    const buffer_range<Buffer> reads[]{source.bytes()}, writes[]{destination.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>((cols-1)/16+1),
                              static_cast<std::uint32_t>((rows-1)/16+1),batches},
                    reads,writes,{static_cast<std::uint32_t>(rows),static_cast<std::uint32_t>(cols),
                                  static_cast<std::uint32_t>(a.row_stride),static_cast<std::uint32_t>(b.row_stride)});
}

}

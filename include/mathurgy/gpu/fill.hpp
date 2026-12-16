#pragma once
#include <mathurgy/gpu/matrix_view.hpp>
#include <bit>

namespace mathurgy::gpu {
namespace detail {

// Immediate repeated 32-bit pattern over logical elements. The pipeline
// determines element width. Zero columns select contiguous indexing;
// a nonzero column count describes pitched rows.
template<class Device, class Pipeline, class Buffer>
void fill_words(Device& device, Pipeline& pipeline, buffer_range<Buffer> output,
                std::uint32_t count, std::uint32_t value,
                std::uint32_t columns = 0, std::uint32_t pitch = 0,
                Buffer* arguments = nullptr) {
    if (!count) return;
    const auto tiles = (count - 1) / 256 + 1;
    const buffer_range<Buffer> writes[]{output};
    if (arguments)
        device.dispatch_indirect(pipeline, *arguments, {}, writes, {count, value, columns, pitch});
    else {
        // Large fills use a 512-group row to limit the final partial row.
        const groups grid = tiles <= 65535u ? groups{tiles} : groups{512, (tiles - 1) / 512 + 1};
        device.dispatch(pipeline, grid, {}, writes, {count, value, columns, pitch});
    }
}
}

// Fill a logical range with a bit-preserving 32-bit value. An optional
// indirect packet selects the full fill grid or zero X groups.
template<class Device, class Pipeline, class T, class Buffer>
    requires (sizeof(T) == 4)
void fill32(Device& device, Pipeline& pipeline, buffer_view<T, Buffer> output, T value,
            Buffer* arguments = nullptr) {
    if (output.size() > UINT32_MAX)
        throw std::length_error("fill exceeds shader index range");
    detail::fill_words(device, pipeline, output.bytes(), static_cast<std::uint32_t>(output.size()),
                       std::bit_cast<std::uint32_t>(value), 0, 0, arguments);
}

// Fill a row-major matrix without changing its inter-row padding.
template<class Device, class Pipeline, class T, class Buffer>
    requires (sizeof(T) == 4)
void fill32(Device& device, Pipeline& pipeline, matrix_view<T, Buffer> output, T value) {
    const auto layout = output.layout();
    if (!layout.rows || !layout.cols) return;
    validate_matrix_indexing(output);
    const auto count = static_cast<std::uint32_t>(layout.rows * layout.cols);
    const auto cols = static_cast<std::uint32_t>(layout.cols);
    const auto pitch = static_cast<std::uint32_t>(layout.row_stride);
    detail::fill_words(device, pipeline, output.bytes(), count, std::bit_cast<std::uint32_t>(value),
                       pitch == cols ? 0u : cols, pitch);
}
}

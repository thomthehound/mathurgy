#pragma once
#include <mathurgy/gpu/scan.hpp>
#include <mathurgy/gpu/matrix.hpp>
#include <mathurgy/gpu/fill.hpp>
#include <span>
#include <bit>
#include <type_traits>
#include <algorithm>
#include <mathurgy/gpu/matrix_view.hpp>

namespace mathurgy::gpu {

// Borrowed CSR storage. Row count comes from the offset extent, and nnz
// from the index/value extents. Offsets are relative to these logical views.
template<class T, class Index, class Buffer>
class csr_view {
    std::size_t column_count;
    buffer_view<Index, Buffer> row_offsets, column_indices;
    buffer_view<T, Buffer> coefficients;

public:
    csr_view(std::size_t cols, buffer_view<Index, Buffer> offsets,
             buffer_view<Index, Buffer> indices, buffer_view<T, Buffer> values)
        : column_count(cols), row_offsets(offsets), column_indices(indices), coefficients(values) {
        if (!offsets.size() || indices.size() != values.size())
            throw std::invalid_argument("invalid CSR view extents");
    }

    std::size_t rows() const noexcept { return row_offsets.size() - 1; }
    std::size_t cols() const noexcept { return column_count; }
    std::size_t nnz() const noexcept { return coefficients.size(); }
    auto offsets() const noexcept { return row_offsets; }
    auto indices() const noexcept { return column_indices; }
    auto values() const noexcept { return coefficients; }
};

// Validate topology at ingestion, before uploading immutable CSR storage.
// Offsets are monotone, begin at zero and end at the index count.
inline void validate_csr(std::uint32_t rows, std::uint32_t source_rows,
                         std::span<const std::uint32_t> offsets,
                         std::span<const std::uint32_t> neighbors) {
    if (offsets.size() != std::size_t(rows) + 1 ||
        offsets.front() != 0 || offsets.back() != neighbors.size())
        throw std::invalid_argument("invalid CSR extent");
    for (std::size_t i = 1; i < offsets.size(); ++i)
        if (offsets[i] < offsets[i - 1]) throw std::invalid_argument("nonmonotone CSR offsets");
    for (const auto index : neighbors)
        if (index >= source_rows) throw std::invalid_argument("CSR index out of range");
}

// Empty rows produce zero; repeated indices contribute with multiplicity.
// The current native storage contract requires a nonempty index allocation.
template<class Device, class Pipeline, class Buffer>
void csr_mean(Device& device, Pipeline& pipeline, std::uint32_t rows, std::uint32_t source_rows,
              std::uint32_t cols, Buffer& input, Buffer& offsets, Buffer& neighbors, Buffer& output) {
    if (!rows || rows > 65535 || !source_rows || !cols || cols > 65535u * 128 ||
        input.size() != matrix_bytes(source_rows, cols) ||
        output.size() != matrix_bytes(rows, cols) ||
        offsets.size() != (std::size_t(rows) + 1) * sizeof(std::uint32_t) ||
        !neighbors.size() || neighbors.size() / sizeof(std::uint32_t) > UINT32_MAX)
        throw std::invalid_argument("invalid CSR mean dimensions");
    Buffer* reads[]{&input, &offsets, &neighbors};
    Buffer* writes[]{&output};
    device.dispatch(pipeline, {(cols + 127) / 128, rows}, reads, writes, {rows, cols, 0, 0});
}
// Sorted row IDs are in [0, rows). The producer guarantees this invariant.
// Lower bounds define the CSR offsets, including empty and trailing rows.
template<class Device, class Pipeline, class Buffer>
void csr_offsets(Device& device, Pipeline& pipeline, std::uint32_t rows,
                 std::uint32_t entries, Buffer& sorted_rows, Buffer& offsets) {
    if (!rows || rows > 65535 || !entries || entries > 65535u * 256 ||
        sorted_rows.size() != std::size_t(entries) * 4 ||
        offsets.size() != (std::size_t(rows) + 1) * 4)
        throw std::invalid_argument("invalid CSR offset buffers");
    Buffer* reads[]{&sorted_rows};
    Buffer* writes[]{&offsets};
    device.dispatch(pipeline, {scan_tiles(rows + 1)}, reads, writes, {rows, entries, 0, 0});
}

// Select the row schedule for the workload; no topology conversion is needed.
enum class csr_row_lanes : std::uint32_t { scalar = 1, eight = 8, thirty_two = 32, workgroup = 128 };

inline std::uint32_t spmv_groups(std::uint32_t rows, csr_row_lanes schedule) {
    switch (schedule) {
    case csr_row_lanes::scalar: case csr_row_lanes::eight:
    case csr_row_lanes::thirty_two: case csr_row_lanes::workgroup: break;
    default: throw std::invalid_argument("invalid CSR row schedule");
    }
    const auto rows_per_group = 128u / static_cast<std::uint32_t>(schedule);
    return rows ? 1 + (rows - 1) / rows_per_group : 0;
}

// Row-grouped CSR; columns need not be ordered and duplicates contribute separately.
// Offsets and column indices are valid by construction. FP32 products and accumulation;
// the workgroup reduction order is not a correctly rounded dot-product contract.
// An indirect packet selects spmv_groups(rows, schedule) for nonempty storage, the
// full fill grid for an all-zero matrix, or zero X groups.
template<class Device, class Pipeline, class Buffer>
void spmv(Device& device, Pipeline& pipeline, Pipeline& fill, csr_view<float, std::uint32_t, Buffer> matrix,
          buffer_view<float, Buffer> x, buffer_view<float, Buffer> y,
          std::type_identity_t<Buffer>* arguments = nullptr, csr_row_lanes schedule = csr_row_lanes::workgroup) {
    if (matrix.rows() > 65535 || matrix.cols() > UINT32_MAX ||
        matrix.nnz() > 65535u * 256 || (matrix.nnz() && (!matrix.rows() || !matrix.cols())) ||
        x.size() != matrix.cols() || y.size() != matrix.rows())
        throw std::invalid_argument("invalid CSR SpMV extent");
    if (!matrix.rows()) return;
    if (!matrix.nnz()) {
        fill32(device, fill, y, 0.f, arguments);
        return;
    }
    const auto rows = static_cast<std::uint32_t>(matrix.rows());
    const buffer_range<Buffer> reads[]{matrix.offsets().bytes(), matrix.indices().bytes(),
                                      matrix.values().bytes(), x.bytes()}, writes[]{y.bytes()};
    const auto groups = spmv_groups(rows, schedule);
    const constants params{rows, static_cast<std::uint32_t>(std::countr_zero(static_cast<std::uint32_t>(schedule))), 0, 0};
    if (arguments) device.dispatch_indirect(pipeline, *arguments, reads, writes, params);
    else device.dispatch(pipeline, {groups}, reads, writes, params);
}

// Use csr_spmv_adaptive for short-row populations with occasional long rows.
// One group owns 128 rows; four local lists classify long rows, which
// share reduction lanes according to the total number of local outliers.
template<class Device, class Pipeline, class Buffer>
void spmv_adaptive(Device& device, Pipeline& pipeline, Pipeline& fill,
                   csr_view<float, std::uint32_t, Buffer> matrix,
                   buffer_view<float, Buffer> x, buffer_view<float, Buffer> y) {
    spmv(device, pipeline, fill, matrix, x, y, nullptr, csr_row_lanes::scalar);
}

// Missing diagonal entries yield zero; duplicates are summed in CSR order.
template<class Device, class Pipeline, class Buffer>
void diagonal(Device& device, Pipeline& pipeline, Pipeline& fill,
              csr_view<float, std::uint32_t, Buffer> a, buffer_view<float, Buffer> destination) {
    const auto n = std::min(a.rows(), a.cols());
    if (destination.size() != n || a.rows() > 65535 || a.cols() > UINT32_MAX ||
        a.nnz() > 65535u * 256 || (a.nnz() && (!a.rows() || !a.cols())))
        throw std::invalid_argument("invalid CSR diagonal extent");
    if (!n) return;
    if (!a.nnz()) {
        fill32(device, fill, destination, 0.f);
        return;
    }
    const auto count = static_cast<std::uint32_t>(n);
    const buffer_range<Buffer> reads[]{a.offsets().bytes(), a.indices().bytes(), a.values().bytes()},
                               writes[]{destination.bytes()};
    device.dispatch(pipeline, {(count+255)/256}, reads, writes, {count, 0, 0, 0});
}

// C = A*B with CSR A and independently pitched dense B and C.
// Columns need not be sorted; duplicates contribute with multiplicity.
// Ordinary FP32 products and accumulation, with up to two columns per lane.
// Packed=true requires csr_spmm_packed and at most 128 RHS columns.
template<bool Packed = false, class Device, class Pipeline, class Buffer>
void spmm(Device& device, Pipeline& pipeline, Pipeline& fill,
          csr_view<float, std::uint32_t, Buffer> a,
          matrix_view<float, Buffer> b, matrix_view<float, Buffer> c) {
    const auto bl = b.layout(), cl = c.layout();
    if (a.cols() != bl.rows || a.rows() != cl.rows || bl.cols != cl.cols ||
        a.rows() > 65535 || a.cols() > UINT32_MAX || a.nnz() > 65535u * 256 ||
        (a.nnz() && (!a.rows() || !a.cols())) || cl.cols > (Packed ? 128u : 65535u * 128))
        throw std::invalid_argument("invalid CSR SpMM extent");
    if (!cl.rows || !cl.cols) return;
    if (!a.nnz()) {
        fill32(device, fill, c, 0.f);
        return;
    }
    validate_matrix_indexing(b); validate_matrix_indexing(c);
    const buffer_range<Buffer> reads[]{a.offsets().bytes(), a.indices().bytes(),
                                      a.values().bytes(), b.bytes()}, writes[]{c.bytes()};
    const auto cols = static_cast<std::uint32_t>(cl.cols);
    const auto rows = static_cast<std::uint32_t>(cl.rows);
    const auto rhs_pitch = static_cast<std::uint32_t>(bl.row_stride);
    const auto output_pitch = static_cast<std::uint32_t>(cl.row_stride);
    if constexpr (Packed) {
        const auto row_lanes = std::bit_ceil((cols + 1) / 2);
        const auto rows_per_group = 128u / row_lanes;
        device.dispatch(pipeline, {1, (rows + rows_per_group - 1) / rows_per_group}, reads, writes,
                        {cols, rhs_pitch, output_pitch, rows,
                         static_cast<std::uint32_t>(std::countr_zero(row_lanes)), 0, 0, 0});
    } else {
        device.dispatch(pipeline, {(cols + 255) / 256, rows}, reads, writes,
                        {cols, rhs_pitch, output_pitch, 0});
    }
}
}

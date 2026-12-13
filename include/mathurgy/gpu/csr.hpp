#pragma once
#include <mathurgy/gpu/scan.hpp>
#include <mathurgy/gpu/matrix.hpp>
#include <span>

namespace mathurgy::gpu {

// Validate topology at ingestion, before uploading immutable CSR storage.
// Offsets are monotone, begin at zero and end at the index count.
inline void validate_csr(std::uint32_t rows, std::uint32_t source_rows,
                         std::span<const std::uint32_t> offsets,
                         std::span<const std::uint32_t> neighbors) {
    if (!rows || !source_rows || offsets.size() != std::size_t(rows) + 1 ||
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

// Row-grouped CSR; columns need not be ordered and duplicates contribute separately.
// Offsets and column indices are valid by construction. FP32 products and accumulation;
// the workgroup reduction order is not a correctly rounded dot-product contract.
// An indirect packet must select the full row grid or zero X groups.
template<class Device, class Pipeline, class Buffer>
void csr_spmv(Device& device, Pipeline& pipeline, std::uint32_t rows,
              std::uint32_t cols, std::uint32_t entries, Buffer& offsets,
              Buffer& columns, Buffer& coefficients, Buffer& vector, Buffer& output,
              Buffer* arguments = nullptr) {
    if (!rows || rows > 65535 || !cols || !entries || entries > 65535u * 256 ||
        offsets.size() != (std::size_t(rows) + 1) * 4 ||
        columns.size() != std::size_t(entries) * 4 || coefficients.size() != columns.size() ||
        vector.size() != std::size_t(cols) * 4 || output.size() != std::size_t(rows) * 4)
        throw std::invalid_argument("invalid CSR SpMV buffers");
    Buffer* reads[]{&offsets, &columns, &coefficients, &vector};
    Buffer* writes[]{&output};
    if (arguments) device.dispatch_indirect(pipeline, *arguments, reads, writes, {rows, 0, 0, 0});
    else device.dispatch(pipeline, {rows}, reads, writes, {rows, 0, 0, 0});
}
}

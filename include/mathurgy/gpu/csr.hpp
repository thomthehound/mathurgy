#pragma once
#include <mathurgy/gpu/runtime.hpp>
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
}

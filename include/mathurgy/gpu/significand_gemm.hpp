#pragma once
#include <mathurgy/core/wide.hpp>
#include <mathurgy/gpu/gemm.hpp>
#include <type_traits>

namespace mathurgy::gpu {

enum class significand_arithmetic { limb32, int64, int64_blocked };

template<unsigned Bits, class Pipeline>
    requires (Bits == 24 || Bits == 53)
struct significand_gemm_pipeline {
    Pipeline multiply;
    Pipeline& fill;
    const unsigned tile;
};

template<unsigned Bits, class Device, class Pipeline>
    requires (Bits == 24 || Bits == 53)
auto make_significand_gemm_pipeline(Device& device, const std::filesystem::path& shaders,
                                    Pipeline& fill, significand_arithmetic arithmetic) {
    kernel id;
    unsigned tile = 16;
    switch (arithmetic) {
    case significand_arithmetic::limb32:
        id = Bits == 24 ? kernel::gemm_significand_exact : kernel::gemm_significand53_exact;
        break;
    case significand_arithmetic::int64:
        id = Bits == 24 ? kernel::gemm_significand_int64 : kernel::gemm_significand53_int64;
        break;
    case significand_arithmetic::int64_blocked:
        if constexpr (Bits == 53)
            throw std::invalid_argument("blocked INT64 requires 24-bit significands");
        id = kernel::gemm_significand_int64_blocked;
        tile = 32;
        break;
    default:
        throw std::invalid_argument("invalid significand arithmetic");
    }
    return significand_gemm_pipeline<Bits, Pipeline>{device.create_pipeline(id, shaders), fill, tile};
}

// Exact scaled-integer contraction. Inputs are signed integer encodings with
// magnitudes <= 2^Bits-1; the producer establishes that range. The result is
// signed INT64 for 24 bits and little-endian two's-complement limbs128 for
// 53 bits. No exponent conversion, rounding, padding or scratch allocation.
// Nonempty contractions require compact complete output tiles, K divisible
// by 16 and K <= 16384. The zero-inner case writes the additive identity.
template<unsigned Bits, class Device, class Pipeline, class Buffer>
    requires (Bits == 24 || Bits == 53)
void gemm_significands(Device& device, significand_gemm_pipeline<Bits, Pipeline>& pipeline,
                       matrix_view<std::conditional_t<Bits == 24, std::int32_t, std::int64_t>, Buffer> a,
                       matrix_view<std::conditional_t<Bits == 24, std::int32_t, std::int64_t>, Buffer> b,
                       matrix_view<std::conditional_t<Bits == 24, std::int64_t, limbs128>, Buffer> c) {
    const auto al = a.layout(), bl = b.layout(), cl = c.layout();
    if (al.cols != bl.rows || al.rows != cl.rows || bl.cols != cl.cols ||
        al.row_stride != al.cols || bl.row_stride != bl.cols || cl.row_stride != cl.cols)
        throw std::invalid_argument("invalid significand GEMM layout");
    if (!cl.rows || !cl.cols) return;
    if (!al.cols) {
        const auto words = c.bytes().size() / sizeof(std::uint32_t);
        if (words > UINT32_MAX) throw std::length_error("significand GEMM fill exceeds shader index range");
        detail::fill_words(device, pipeline.fill, c.bytes(), static_cast<std::uint32_t>(words), 0);
        return;
    }
    if (al.cols > 16384 || al.cols % 16 ||
        cl.rows % pipeline.tile || cl.cols % pipeline.tile ||
        cl.rows > 65535u * pipeline.tile || cl.cols > 65535u * pipeline.tile)
        throw std::invalid_argument("invalid significand GEMM tile extent");
    validate_matrix_indexing(a); validate_matrix_indexing(b); validate_matrix_indexing(c);
    const dimensions d{static_cast<std::uint32_t>(cl.rows), static_cast<std::uint32_t>(cl.cols),
                       static_cast<std::uint32_t>(al.cols)};
    const buffer_range<Buffer> reads[]{a.bytes(), b.bytes()}, writes[]{c.bytes()};
    device.dispatch(pipeline.multiply, {d.cols/pipeline.tile, d.rows/pipeline.tile}, reads, writes,
                    {d.rows, d.cols, d.inner, 0});
}
}

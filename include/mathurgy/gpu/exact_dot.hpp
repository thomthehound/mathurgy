#pragma once
#include <mathurgy/core/fixed.hpp>
#include <mathurgy/gpu/reduction.hpp>
#include <optional>

namespace mathurgy::gpu {

template<format F, class Pipeline>
struct exact_banded_dot_pipelines {
    Pipeline dot;
    Pipeline& reduce;
    Pipeline& fill;
};

template<format F, class Device, class Pipeline>
    requires (F == format::bf16 || F == format::fp32)
auto make_exact_banded_dot_pipelines(Device& device, const std::filesystem::path& shaders,
                                     Pipeline& reduce, Pipeline& fill) {
    constexpr auto dot = F == format::bf16 ? kernel::dot_bf16_bands : kernel::dot_fp32_bands;
    return exact_banded_dot_pipelines<F, Pipeline>{device.create_pipeline(dot, shaders),
                                                   reduce, fill};
}

// Exact finite BF16 or FP32 contraction. Each 1024-element tile accumulates signed
// radix-65536 coefficients in shared int32 bins, with magnitude < 2^26. Global coefficients
// have magnitude below 2^40 and remain in redundant signed 64-bit form.
template<format F, class Device>
    requires (F == format::bf16 || F == format::fp32)
class exact_banded_dot {
    static constexpr std::uint32_t width = 1024;
    using accumulator = banded_dot_accumulator<F>;
    using operand = std::conditional_t<F == format::bf16, packed_pair<format::bf16>, float>;
    using buffer = decltype(std::declval<Device&>().allocate(4, memory::device));
    Device& device;
    std::uint32_t count, tiles;
    std::optional<buffer> partial;
public:
    exact_banded_dot(Device& d, std::uint32_t elements)
        : device(d), count(elements), tiles(elements / width + (elements % width != 0)) {
        if (count > 65535u * 256) throw std::invalid_argument("invalid exact dot extent");
        if (tiles)
            partial.emplace(device.allocate(std::size_t(tiles) * accumulator::band_count * 4, memory::device));
    }

    template<class Pipeline>
    void record(exact_banded_dot_pipelines<F, Pipeline>& pipelines,
                buffer_view<operand, buffer> a,
                buffer_view<operand, buffer> b,
                buffer_view<accumulator, buffer> total) {
        const auto elements = F == format::bf16 ? (count + 1) / 2 : count;
        if (a.size() != elements || b.size() != a.size() || total.size() != 1)
            throw std::invalid_argument("invalid exact dot buffers");
        if (!count) {
            detail::fill_words(device, pipelines.fill, total.bytes(), sizeof(accumulator) / 4, 0);
            return;
        }
        using range = buffer_range<buffer>;
        const range reads[]{a.bytes(), b.bytes()}, scratch[]{range(*partial)}, writes[]{total.bytes()};
        device.dispatch(pipelines.dot, {tiles}, reads, scratch, {count, tiles, width, 0});
        device.dispatch(pipelines.reduce, {accumulator::band_count}, scratch, writes, {tiles, 0, 0, 0});
    }
};

template<class Pipeline>
struct exact_fp16_dot_pipelines {
    Pipeline dot, reduce;
    Pipeline& fill;
};

template<class Device, class Pipeline>
auto make_exact_fp16_dot_pipelines(Device& device, const std::filesystem::path& shaders, Pipeline& fill) {
    return exact_fp16_dot_pipelines{device.create_pipeline(kernel::dot_fp16_exact, shaders),
                                    device.create_pipeline(kernel::reduce_fp16_exact, shaders), fill};
}

// Round resident exact accumulators directly to FP32, nearest even.
// The supplied pipeline must match the accumulator representation.
template<class Device, class Pipeline, class Buffer, class Accumulator>
    requires (std::is_same_v<Accumulator, fp16_dot_accumulator> ||
              std::is_same_v<Accumulator, bf16_dot_accumulator> ||
              std::is_same_v<Accumulator, fp32_dot_accumulator>)
void round_fp32(Device& device, Pipeline& pipeline,
                buffer_view<Accumulator, Buffer> input, buffer_view<float, Buffer> output) {
    if (input.size() != output.size() || input.size() > 65535u * 256)
        throw std::invalid_argument("invalid accumulator conversion extent");
    if (!input.size()) return;
    const auto count = static_cast<std::uint32_t>(input.size());
    const buffer_range<Buffer> reads[]{input.bytes()}, writes[]{output.bytes()};
    device.dispatch(pipeline, {(count + 255) / 256}, reads, writes, {count, 0, 0, 0});
}

// Exact sum of products of finite binary16 values, with no floating-point
// operations or rounding. Nonfinite logical inputs are outside the contract.
// Every product has magnitude < 2^80 in units of 2^-48; fewer than 2^24
// terms need at most 105 signed bits. All intermediate sums fit as well.
template<class Device>
class exact_fp16_dot {
    using buffer = decltype(std::declval<Device&>().allocate(4, memory::device));
    using range = buffer_range<buffer>;
    static constexpr std::uint32_t dot_width = 1024, reduce_width = 256;
    Device& device;
    std::uint32_t count;
    std::vector<buffer> levels;

public:
    exact_fp16_dot(Device& d, std::uint32_t elements) : device(d), count(elements) {
        if (count > 65535u * 256)
            throw std::invalid_argument("invalid exact dot extent");
        for (auto n = (count + dot_width - 1) / dot_width; n > 1; n = (n + reduce_width - 1) / reduce_width)
            levels.push_back(device.allocate(std::size_t(n) * sizeof(fp16_dot_accumulator), memory::device));
    }

    template<class Pipeline>
    void record(exact_fp16_dot_pipelines<Pipeline>& pipelines,
                buffer_view<packed_pair<format::fp16>, buffer> a,
                buffer_view<packed_pair<format::fp16>, buffer> b,
                buffer_view<fp16_dot_accumulator, buffer> total) {
        if (a.size() != (count + 1) / 2 || b.size() != a.size() || total.size() != 1)
            throw std::invalid_argument("invalid exact dot buffers");
        if (!count) {
            detail::fill_words(device, pipelines.fill, total.bytes(), 4, 0);
            return;
        }
        auto n = (count + dot_width - 1) / dot_width;
        auto destination = levels.empty() ? total.bytes() : range(levels.front());
        const range reads[]{a.bytes(), b.bytes()}, writes[]{destination};
        device.dispatch(pipelines.dot, {n}, reads, writes, {count, dot_width, 0, 0});
        for (std::size_t i = 0; i < levels.size(); ++i) {
            const auto source = destination;
            destination = i + 1 < levels.size() ? range(levels[i + 1]) : total.bytes();
            const auto groups = (n + reduce_width - 1) / reduce_width;
            const range inputs[]{source}, outputs[]{destination};
            device.dispatch(pipelines.reduce, {groups}, inputs, outputs, {n, reduce_width, 0, 0});
            n = groups;
        }
    }
};
}

#pragma once
#include <mathurgy/core/fixed.hpp>
#include <mathurgy/gpu/reduction.hpp>

namespace mathurgy::gpu {

template<class Pipeline>
struct exact_bf16_dot_pipelines {
    Pipeline dot, reduce;
    Pipeline& fill;
};

template<class Device, class Pipeline>
auto make_exact_bf16_dot_pipelines(Device& device, const std::filesystem::path& shaders, Pipeline& fill) {
    return exact_bf16_dot_pipelines{device.create_pipeline(kernel::dot_bf16_bands, shaders),
                                    device.create_pipeline(kernel::reduce_bf16_bands, shaders), fill};
}

// Exact finite BF16 contraction. Each 256-element tile accumulates signed
// radix-65536 coefficients in shared int32 bins. Global coefficients
// have magnitude below 2^40 and remain in redundant signed 64-bit form.
template<class Device>
class exact_bf16_dot {
    using buffer = decltype(std::declval<Device&>().allocate(4, memory::device));
    Device& device;
    std::uint32_t count, tiles;
    std::optional<buffer> partial;
public:
    exact_bf16_dot(Device& d, std::uint32_t elements)
        : device(d), count(elements), tiles(elements / 256 + (elements % 256 != 0)) {
        if (tiles > 65535) throw std::invalid_argument("invalid exact dot extent");
        if (tiles)
            partial.emplace(device.allocate(std::size_t(tiles) * bf16_dot_accumulator::band_count * 4, memory::device));
    }

    template<class Pipeline>
    void record(exact_bf16_dot_pipelines<Pipeline>& pipelines,
                buffer_view<packed_pair<format::bf16>, buffer> a,
                buffer_view<packed_pair<format::bf16>, buffer> b,
                buffer_view<bf16_dot_accumulator, buffer> total) {
        if (a.size() != (count + 1) / 2 || b.size() != a.size() || total.size() != 1)
            throw std::invalid_argument("invalid exact dot buffers");
        if (!count) {
            detail::fill_words(device, pipelines.fill, total.bytes(), sizeof(bf16_dot_accumulator) / 4, 0);
            return;
        }
        using range = buffer_range<buffer>;
        const range reads[]{a.bytes(), b.bytes()}, scratch[]{range(*partial)}, writes[]{total.bytes()};
        device.dispatch(pipelines.dot, {tiles}, reads, scratch, {count, tiles, 0, 0});
        device.dispatch(pipelines.reduce, {bf16_dot_accumulator::band_count}, scratch, writes, {tiles, 0, 0, 0});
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
              std::is_same_v<Accumulator, bf16_dot_accumulator>)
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
    Device& device;
    std::uint32_t count;
    std::vector<buffer> levels;

public:
    exact_fp16_dot(Device& d, std::uint32_t elements) : device(d), count(elements) {
        if (count > 65535u * 256)
            throw std::invalid_argument("invalid exact dot extent");
        for (auto n = (count + 255) / 256; n > 1; n = (n + 255) / 256)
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
        auto n = (count + 255) / 256;
        auto destination = levels.empty() ? total.bytes() : range(levels.front());
        const range reads[]{a.bytes(), b.bytes()}, writes[]{destination};
        device.dispatch(pipelines.dot, {n}, reads, writes, {count, 256, 0, 0});
        for (std::size_t i = 0; i < levels.size(); ++i) {
            const auto source = destination;
            destination = i + 1 < levels.size() ? range(levels[i + 1]) : total.bytes();
            const auto groups = (n + 255) / 256;
            const range inputs[]{source}, outputs[]{destination};
            device.dispatch(pipelines.reduce, {groups}, inputs, outputs, {n, 256, 0, 0});
            n = groups;
        }
    }
};
}

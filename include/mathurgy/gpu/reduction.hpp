#pragma once
#include <mathurgy/gpu/indirect.hpp>
#include <mathurgy/core/binary.hpp>
#include <mathurgy/gpu/fill.hpp>
#include <mathurgy/gpu/kernels.hpp>
#include <mathurgy/gpu/vector.hpp>
#include <filesystem>
#include <stdexcept>
#include <span>
#include <optional>
#include <utility>
#include <vector>
#include <array>

namespace mathurgy::gpu {

// Fixed-width contiguous blocks; the final block may be shorter.
// The supplied pipeline selects uint32 modulo addition or ordinary FP32 addition.
// FP32 covers finite normal or zero inputs without overflow or nonzero subnormal intermediates;
// it is not a correctly rounded or order-independent reduction.
// An indirect packet must select the full grid or zero X groups.
template<class Device, class Pipeline, class Buffer>
void reduce_blocks_32(Device& device, Pipeline& pipeline, std::uint32_t count,
                      std::uint32_t width, buffer_range<Buffer> input, buffer_range<Buffer> output,
                      Buffer* arguments = nullptr) {
    if (!count || count > 65535u * 256 || !width || width > 65535u * 256)
        throw std::invalid_argument("invalid reduction extent");
    const auto blocks = (count - 1) / width + 1;
    if (blocks > 65535 || input.size() != std::size_t(count) * 4 ||
        output.size() != std::size_t(blocks) * 4)
        throw std::invalid_argument("invalid reduction buffers");
    const buffer_range<Buffer> reads[]{input}, writes[]{output};
    if (arguments) device.dispatch_indirect(pipeline, *arguments, reads, writes, {count, width, 0, 0});
    else device.dispatch(pipeline, {blocks}, reads, writes, {count, width, 0, 0});
}

template<class Device, class Pipeline, class Buffer>
void reduce_blocks_32(Device& device, Pipeline& pipeline, std::uint32_t count,
                      std::uint32_t width, Buffer& input, Buffer& output, Buffer* arguments = nullptr) {
    reduce_blocks_32(device, pipeline, count, width, buffer_range(input), buffer_range(output), arguments);
}

// One physical word contains two consecutive encodings, low half first.
template<format F>
    requires (F == format::fp16 || F == format::bf16)
struct packed_pair {
    std::uint32_t bits;
};
static_assert(sizeof(packed_pair<format::fp16>) == 4 && sizeof(packed_pair<format::bf16>) == 4);

template<format F, class Pipeline>
    requires (F == format::fp16 || F == format::bf16)
struct narrow_dot_pipelines {
    Pipeline dot;
    Pipeline& reduce;
    Pipeline& fill;
};

template<format F, class Device, class Pipeline>
auto make_narrow_dot_pipelines(Device& device, const std::filesystem::path& shaders,
                               Pipeline& reduce, Pipeline& fill) {
    constexpr auto k = F == format::fp16 ? kernel::dot_fp16_fp32 : kernel::dot_bf16_fp32;
    return narrow_dot_pipelines<F, Pipeline>{device.create_pipeline(k, shaders), reduce, fill};
}

template<class Device>
class sum32 {
    using buffer = decltype(std::declval<Device&>().allocate(4, memory::device));
    Device& device;
    std::uint32_t count;
    std::vector<buffer> levels;

    using range = buffer_range<buffer>;

    template<class Pipeline>
    void finish(Pipeline& reduce, range source, std::uint32_t n,
                std::size_t first_level, range total, std::span<buffer* const> arguments = {}) {
        for (std::size_t i = first_level; i < levels.size(); ++i) {
            const range level(levels[i]);
            reduce_blocks_32(device, reduce, n, 256, source, level,
                             arguments.empty() ? nullptr : arguments[i - first_level]);
            n = (n + 255) / 256;
            source = level;
        }
        reduce_blocks_32(device, reduce, n, 256, source, total,
                         arguments.empty() ? nullptr : arguments.back());
    }

    template<class Pipeline>
    void sum_ranges(Pipeline& reduce, Pipeline& fill, range input, range total) {
        if (input.size() != std::size_t(count) * 4 || total.size() != 4)
            throw std::invalid_argument("invalid sum buffers");
        if (!count) detail::fill_words(device, fill, total, 1, 0);
        else finish(reduce, input, count, 0, total);
    }

    template<bool Packed = false, class Pipeline>
    void dot_ranges(Pipeline& dot, Pipeline& reduce, Pipeline& fill, range a, range b, range total,
                    std::span<buffer* const> arguments) {
        const auto words = Packed ? (count + 1) / 2 : count;
        if (a.size() != std::size_t(words) * 4 || b.size() != a.size() || total.size() != 4 ||
            (!arguments.empty() && arguments.size() != levels.size() + 1))
            throw std::invalid_argument("invalid dot product buffers");
        if (!count) {
            detail::fill_words(device, fill, total, 1, 0, 0, 0,
                               arguments.empty() ? nullptr : arguments.front());
            return;
        }
        const auto tiles = (count + 255) / 256;
        const auto destination = levels.empty() ? total : range(levels.front());
        const range reads[]{a, b}, writes[]{destination};
        if (arguments.empty()) device.dispatch(dot, {tiles}, reads, writes, {count, 256, 0, 0});
        else device.dispatch_indirect(dot, *arguments.front(), reads, writes, {count, 256, 0, 0});
        if (!levels.empty()) finish(reduce, destination, tiles, 1, total,
                                   arguments.empty() ? arguments : arguments.subspan(1));
    }

public:
    sum32(Device& d, std::uint32_t elements) : device(d), count(elements) {
        if (count > 65535u * 256)
            throw std::invalid_argument("invalid reduction extent");
        std::array<std::size_t,2> sizes{};
        std::size_t used = 0;
        for (auto n = (count + 255) / 256; n > 1; n = (n + 255) / 256)
            sizes[used++] = std::size_t(n)*4;
        if (used == 1)
            levels.push_back(device.allocate(sizes.front(), memory::device));
        else if (used == 2)
            levels = device.allocate_group(sizes);
    }

    template<class Pipeline>
    void record(Pipeline& reduce, Pipeline& fill, buffer& input, buffer& total) {
        sum_ranges(reduce, fill, range(input), range(total));
    }

    // The pipeline must match the representation: ordinary FP32 or modulo uint32.
    template<class Pipeline, class T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, std::uint32_t>)
    void record(Pipeline& reduce, Pipeline& fill, buffer_view<T, buffer> input, buffer_view<T, buffer> total) {
        sum_ranges(reduce, fill, input.bytes(), total.bytes());
    }

    // FP32 dot products fuse the initial product with the first reduction level.
    // Subsequent levels use the ordinary FP32 sum pipeline.
    // Optional indirect packets, one nonnull buffer per level, must all select
    // the full grid or zero X groups. An empty dot uses one fill group.
    // A disabled reduction leaves its output unchanged.
    template<class Pipeline>
    void record_dot(Pipeline& dot, Pipeline& reduce, Pipeline& fill, buffer& a, buffer& b, buffer& total,
                    std::span<buffer* const> arguments = {}) {
        dot_ranges(dot, reduce, fill, range(a), range(b), range(total), arguments);
    }

    template<class Pipeline>
    void record_dot(Pipeline& dot, Pipeline& reduce, Pipeline& fill, buffer_view<float, buffer> a,
                    buffer_view<float, buffer> b, buffer_view<float, buffer> total,
                    std::span<buffer* const> arguments = {}) {
        dot_ranges(dot, reduce, fill, a.bytes(), b.bytes(), total.bytes(), arguments);
    }

    // Ordinary Euclidean norm. Squared products and their sum must be
    // representable under the ordinary FP32 dot contract; this is not a
    // scaled overflow/underflow-resistant norm.
    template<class Pipeline>
    void record_norm2(Pipeline& dot, Pipeline& reduce, Pipeline& fill, Pipeline& root,
                      buffer_view<float, buffer> input, buffer_view<float, buffer> total) {
        record_dot(dot, reduce, fill, input, input, total);
        sqrt_inplace(device, root, total);
    }

    // The workspace count is the logical scalar extent, not the packed word count.
    // Widen in registers, then accumulate in FP32; ignore an odd final high half.
    // Finite normal or zero widened inputs; no overflow or nonzero subnormal
    // intermediates. This is an ordinary FP32 dot, not a correctly rounded dot.
    template<format F, class Pipeline>
    void record_dot(narrow_dot_pipelines<F, Pipeline>& pipelines, buffer_view<packed_pair<F>, buffer> a,
                    buffer_view<packed_pair<F>, buffer> b, buffer_view<float, buffer> total,
                    std::span<buffer* const> arguments = {}) {
        dot_ranges<true>(pipelines.dot, pipelines.reduce, pipelines.fill, a.bytes(), b.bytes(), total.bytes(), arguments);
    }
};

template<class Pipeline, bool Packed = false>
struct segmented_sum_pipelines {
    Pipeline uint_sum, fp32_sum;
    Pipeline& fill;
};

template<bool Packed = false, class Device, class Pipeline>
auto make_segmented_sum_pipelines(Device& device, const std::filesystem::path& shaders, Pipeline& fill) {
    return segmented_sum_pipelines<Pipeline,Packed>{
        device.create_pipeline(Packed ? kernel::segmented_sum_packed_uint : kernel::segmented_sum_uint, shaders),
        device.create_pipeline(Packed ? kernel::segmented_sum_packed_fp32 : kernel::segmented_sum_fp32, shaders),
        fill};
}

// Offsets are relative to the logical input, monotone, start at zero and
// end at input.size(). The producer owns that invariant. Empty segments
// yield zero; an entirely empty input needs only the destination binding.
// Packed selects four 32-lane segment owners per workgroup instead of one
// 128-lane owner. The pipeline collection determines the dispatch geometry;
// FP32 accumulation order differs.
template<class Device, class Pipeline, bool Packed, class T, class Buffer>
    requires (std::is_same_v<T, float> || std::is_same_v<T, std::uint32_t>)
void segmented_sum(Device& device, segmented_sum_pipelines<Pipeline,Packed>& pipelines,
                   buffer_view<T, Buffer> input, buffer_view<std::uint32_t, Buffer> offsets,
                   buffer_view<T, Buffer> output) {
    if (input.size() > 65535u * 256 || output.size() > 65535 ||
        offsets.size() != output.size() + 1 || (!output.size() && input.size()))
        throw std::invalid_argument("invalid segmented reduction extent");
    if (!output.size()) return;
    if (!input.size()) {
        fill32(device, pipelines.fill, output, T{0});
        return;
    }
    auto& pipeline = [&]() -> Pipeline& {
        if constexpr (std::is_same_v<T, float>) return pipelines.fp32_sum;
        else return pipelines.uint_sum;
    }();
    const buffer_range<Buffer> reads[]{input.bytes(), offsets.bytes()}, writes[]{output.bytes()};
    const auto segments=static_cast<std::uint32_t>(output.size());
    device.dispatch(pipeline, {Packed ? (segments+3)/4 : segments}, reads, writes,
                    {static_cast<std::uint32_t>(input.size()), Packed ? segments : 0u, 0, 0});
}

// Device-generated segment count, at most capacity. Offsets contain count+1
// valid entries for the actual segment count; remaining capacity is untouched.
// The producer guarantees monotone offsets within the input allocation.
template<class Device, class Pipeline, class Buffer>
void segmented_sum_32_dynamic(Device& device, Pipeline& groups_kernel, Pipeline& reduce,
                              std::uint32_t capacity, Buffer& input, Buffer& offsets,
                              Buffer& segment_count, Buffer& arguments, Buffer& output) {
    if (!capacity || capacity > 65535u * 256 || !input.size() || input.size() % 4 ||
        input.size() / 4 > 65535u * 256 ||
        offsets.size() != (std::size_t(capacity) + 1) * 4 ||
        output.size() != std::size_t(capacity) * 4)
        throw std::invalid_argument("invalid dynamic segmented reduction buffers");
    constexpr unsigned row_width = 256;
    dispatch_groups(device, groups_kernel, capacity, 1, row_width, segment_count, arguments);
    Buffer* reads[]{&input, &offsets, &segment_count};
    Buffer* writes[]{&output};
    device.dispatch_indirect(reduce, arguments, reads, writes, {0, row_width, 0, 0});
}

// Counts keys in [0,bins); other keys do not contribute. Output is overwritten.
// Workgroup-private bins eliminate global atomic contention.
template<class Device>
class histogram_uint {
    using buffer = decltype(std::declval<Device&>().allocate(4, memory::device));
    Device& device;
    std::uint32_t count, bins, tiles;
    std::optional<buffer> partial;

public:
    histogram_uint(Device& d, std::uint32_t elements, std::uint32_t bin_count)
        : device(d), count(elements), bins(bin_count), tiles(elements / 4096 + (elements % 4096 != 0)) {
        if (!count || count > 65535u * 256 || !bins || bins > 256)
            throw std::invalid_argument("invalid histogram extent");
        if (tiles > 1)
            partial.emplace(device.allocate(std::size_t(tiles) * bins * 4, memory::device));
    }

    template<class Pipeline>
    void record(Pipeline& histogram, Pipeline& reduce, buffer& keys, buffer& output) {
        if (keys.size() != std::size_t(count) * 4 || output.size() != std::size_t(bins) * 4)
            throw std::invalid_argument("invalid histogram buffers");
        auto& destination = partial ? *partial : output;
        buffer* reads[]{&keys};
        buffer* writes[]{&destination};
        device.dispatch(histogram, {tiles}, reads, writes, {count, bins, tiles, 0});
        if (partial)
            reduce_blocks_32(device, reduce, bins * tiles, tiles, *partial, output);
    }
};
}

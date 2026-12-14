#pragma once
#include <mathurgy/gpu/fill.hpp>
#include <mathurgy/gpu/kernels.hpp>
#include <span>
#include <algorithm>

namespace mathurgy::gpu {

enum class indexed_operation : std::uint32_t { sum, minimum, maximum };

inline std::uint32_t indexed_identity(indexed_operation op) {
    switch (op) {
    case indexed_operation::sum: case indexed_operation::maximum: return 0;
    case indexed_operation::minimum: return UINT32_MAX;
    }
    throw std::invalid_argument("invalid indexed reduction operation");
}

// Stable destination incidence. Caller owns all storage; offsets are
// relative to incidence, whose entries index the original value population.
// Outputs must not overlap keys or each other. Failure leaves outputs unspecified.
inline void prepare_indexed(std::span<const std::uint32_t> keys,
                            std::span<std::uint32_t> offsets,
                            std::span<std::uint32_t> incidence) {
    if (offsets.empty() || offsets.size()-1>65535 || keys.size()>65535u*256 ||
        incidence.size()!=keys.size())
        throw std::invalid_argument("invalid indexed topology extent");
    std::fill(offsets.begin(),offsets.end(),0u);
    for (auto key : keys) {
        if (key>=offsets.size()-1) throw std::invalid_argument("indexed destination out of range");
        ++offsets[key+1];
    }
    for (std::size_t i=1;i<offsets.size();++i) offsets[i]+=offsets[i-1];
    for (std::uint32_t i=0;i<keys.size();++i)
        incidence[offsets[keys[i]]++]=i;
    for (std::size_t i=offsets.size()-1;i>0;--i) offsets[i]=offsets[i-1];
    offsets[0]=0;
}

// Native uint32 accumulation into caller-initialized destinations.
// Sum is modulo 2^32; min/max use unsigned ordering. Unreferenced
// destinations remain unchanged. Producer guarantees keys < output.size()
// and disjoint writable storage. No allocation, initialization or wait.
template<class Device, class Pipeline, class Buffer>
void indexed_accumulate(Device& device, Pipeline& atomic, indexed_operation op,
                        buffer_view<std::uint32_t, Buffer> keys,
                        buffer_view<std::uint32_t, Buffer> values,
                        buffer_view<std::uint32_t, Buffer> output) {
    indexed_identity(op);
    if (keys.size()!=values.size() || keys.size()>65535u*256 ||
        output.size()>65535 || (keys.size() && !output.size()))
        throw std::invalid_argument("invalid indexed accumulation extent");
    if (!keys.size()) return;
    const buffer_range<Buffer> reads[]{keys.bytes(),values.bytes()}, writes[]{output.bytes()};
    device.dispatch(atomic,{static_cast<std::uint32_t>((keys.size()+255)/256)},reads,writes,
                    {static_cast<std::uint32_t>(keys.size()),static_cast<std::uint32_t>(op),0,0});
}

// Destination-owned reduction over prepared incidence. Overwrites every
// destination, including empty segments (identity). The producer guarantees
// monotone offsets beginning at zero and ending at incidence.size(), and
// incidence indices within values. Values and topology are borrowed independently.
// Each incidence contributes once; repeated source indices contribute repeatedly.
// Select indexed_gather_uint or indexed_gather_fp32 to match T.
// FP32 supports sum only: each lane sums its strided entries in incidence order,
// then a fixed radix-2 tree combines lanes. Ordinary finite normal/zero arithmetic;
// no overflow or nonzero subnormal intermediates. No exact or order-independent sum.
template<class Device, class Pipeline, class T, class Buffer>
    requires (std::is_same_v<T,std::uint32_t> || std::is_same_v<T,float>)
void indexed_reduce(Device& device, Pipeline& gather, Pipeline& fill, indexed_operation op,
                    buffer_view<T, Buffer> values, buffer_view<std::uint32_t, Buffer> offsets,
                    buffer_view<std::uint32_t, Buffer> incidence, buffer_view<T, Buffer> output) {
    const auto identity=indexed_identity(op);
    if constexpr (std::is_same_v<T,float>)
        if (op!=indexed_operation::sum) throw std::invalid_argument("FP32 indexed reduction requires sum");
    if (output.size()>65535 || offsets.size()!=output.size()+1 ||
        incidence.size()>65535u*256 || values.size()>65535u*256 ||
        (incidence.size() && (!output.size() || !values.size())))
        throw std::invalid_argument("invalid indexed reduction extent");
    if (!output.size()) return;
    if (!incidence.size()) {
        fill32(device,fill,output,static_cast<T>(identity));
        return;
    }
    const buffer_range<Buffer> reads[]{values.bytes(),offsets.bytes(),incidence.bytes()}, writes[]{output.bytes()};
    device.dispatch(gather,{static_cast<std::uint32_t>(output.size())},reads,writes,
                    {static_cast<std::uint32_t>(op),0,0,0});
}

}

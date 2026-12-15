#pragma once
#include <mathurgy/gpu/gemm.hpp>
#include <bit>
#include <cmath>

namespace mathurgy::gpu {

namespace detail {
template<class Buffer>
void validate_attention(float scale,matrix_view<float,Buffer> queries,matrix_view<float,Buffer> keys,
                        matrix_view<float,Buffer> values,buffer_view<std::uint32_t,Buffer> intervals,
                        matrix_view<float,Buffer> output) {
    const auto q=queries.layout(), k=keys.layout(), v=values.layout(), o=output.layout();
    if (!q.cols || !v.cols || q.cols!=k.cols || k.rows!=v.rows ||
        o.rows!=q.rows || o.cols!=v.cols || q.rows>65535 || k.rows>65535 ||
        q.cols>65535 || v.cols>65535 || intervals.size()!=2*q.rows ||
        !(scale>0.f && std::isnormal(scale)))
        throw std::invalid_argument("invalid attention extent or scale");
    validate_matrix_indexing(queries); validate_matrix_indexing(keys);
    validate_matrix_indexing(values); validate_matrix_indexing(output);
}
}

// Materialized FP32 attention: softmax(scale*Q*K^T)*V.
// One [first,last) uint32 interval per query, with 0<=first<=last<=keys.
// Mask producer owns this invariant. Finite inputs, dot intermediates
// and scaled logits, and finite output accumulation intermediates;
// exponential underflow is allowed. Empty intervals
// and zero key populations yield zero. Scratch becomes probabilities.
// Writable views are disjoint from all other live views.
template<class Device,class Pipeline,unsigned Tile,class Buffer>
void attention_materialized(Device& device,gemm_pipelines<Pipeline,Tile>& gemm_kernels,
                            Pipeline& softmax,float scale,
                            matrix_view<float,Buffer> queries,matrix_view<float,Buffer> keys,
                            matrix_view<float,Buffer> values,
                            buffer_view<std::uint32_t,Buffer> intervals,
                            matrix_view<float,Buffer> probabilities,
                            matrix_view<float,Buffer> output) {
    detail::validate_attention(scale,queries,keys,values,intervals,output);
    const auto q=queries.layout(), k=keys.layout(), p=probabilities.layout();
    if (p.rows!=q.rows || p.cols!=k.rows)
        throw std::invalid_argument("invalid attention probability extent");
    validate_matrix_indexing(probabilities);
    if (!q.rows) return;
    if (!k.rows) {
        fill32(device,gemm_kernels.fill,output,0.f);
        return;
    }
    gemm(device,gemm_kernels,queries,keys,probabilities,matrix_op::none,matrix_op::transpose);
    const buffer_range<Buffer> reads[]{intervals.bytes()}, writes[]{probabilities.bytes()};
    device.dispatch(softmax,{static_cast<std::uint32_t>(q.rows)},reads,writes,
        {static_cast<std::uint32_t>(k.rows),static_cast<std::uint32_t>(p.row_stride),
         std::bit_cast<std::uint32_t>(scale),0});
    gemm(device,gemm_kernels,probabilities,values,output);
}

// Same mathematical and mask contract as materialized attention, with
// online tile normalization and no global score/probability workspace.
// Each 128-channel output tile owns its row segment and computes scores.
template<class Device,class Pipeline,class Buffer>
void attention_tiled(Device& device,Pipeline& pipeline,Pipeline& fill,float scale,
                     matrix_view<float,Buffer> queries,matrix_view<float,Buffer> keys,
                     matrix_view<float,Buffer> values,buffer_view<std::uint32_t,Buffer> intervals,
                     matrix_view<float,Buffer> output) {
    detail::validate_attention(scale,queries,keys,values,intervals,output);
    const auto q=queries.layout(), k=keys.layout(), v=values.layout(), o=output.layout();
    if (!q.rows) return;
    if (!k.rows) {
        fill32(device,fill,output,0.f);
        return;
    }
    const buffer_range<Buffer> reads[]{queries.bytes(),keys.bytes(),values.bytes(),intervals.bytes()},
        writes[]{output.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>(q.rows),static_cast<std::uint32_t>((v.cols+127)/128)},
        reads,writes,{static_cast<std::uint32_t>(q.cols),static_cast<std::uint32_t>(v.cols),
            static_cast<std::uint32_t>(q.row_stride),static_cast<std::uint32_t>(k.row_stride),
            static_cast<std::uint32_t>(v.row_stride),static_cast<std::uint32_t>(o.row_stride),
            std::bit_cast<std::uint32_t>(scale),0});
}

// Each partial stores a normalized value vector, maximum and shifted
// denominator for at most 256 selected keys. Rows are query-major.
// Unused partitions are not written or consumed.
inline constexpr row_major_layout attention_partial_layout(std::uint32_t queries,
    std::uint32_t keys,std::uint32_t channels) {
    if (queries>65535 || keys>65535 || !channels || channels>65535)
        throw std::invalid_argument("invalid attention partial extent");
    return {std::size_t(queries)*((keys+255)/256),std::size_t(channels)+2};
}

template<class Device,class Pipeline,class Buffer>
void attention_split(Device& device,Pipeline& evaluate,Pipeline& merge,Pipeline& fill,float scale,
                     matrix_view<float,Buffer> queries,matrix_view<float,Buffer> keys,
                     matrix_view<float,Buffer> values,buffer_view<std::uint32_t,Buffer> intervals,
                     matrix_view<float,Buffer> partials,matrix_view<float,Buffer> output) {
    detail::validate_attention(scale,queries,keys,values,intervals,output);
    const auto q=queries.layout(), k=keys.layout(), v=values.layout(),
               p=partials.layout(), o=output.layout();
    const auto partitions=static_cast<std::uint32_t>((k.rows+255)/256);
    const auto required=attention_partial_layout(static_cast<std::uint32_t>(q.rows),
        static_cast<std::uint32_t>(k.rows),static_cast<std::uint32_t>(v.cols));
    if (p.rows!=required.rows || p.cols!=required.cols)
        throw std::invalid_argument("invalid attention partial layout");
    validate_matrix_indexing(partials);
    if (!q.rows) return;
    if (!k.rows) {
        fill32(device,fill,output,0.f);
        return;
    }
    const auto rows=static_cast<std::uint32_t>(q.rows);
    const auto channels=static_cast<std::uint32_t>(v.cols);
    const buffer_range<Buffer> reads[]{queries.bytes(),keys.bytes(),values.bytes(),intervals.bytes()},
        writes[]{partials.bytes()};
    device.dispatch(evaluate,{rows,(channels+127)/128,partitions},reads,writes,
        {static_cast<std::uint32_t>(q.cols),channels,static_cast<std::uint32_t>(q.row_stride),
         static_cast<std::uint32_t>(k.row_stride),static_cast<std::uint32_t>(v.row_stride),
         static_cast<std::uint32_t>(p.row_stride),std::bit_cast<std::uint32_t>(scale),partitions});
    const buffer_range<Buffer> merge_reads[]{partials.bytes(),intervals.bytes()},
        merge_writes[]{output.bytes()};
    device.dispatch(merge,{rows,(channels+127)/128},merge_reads,merge_writes,
        {channels,partitions,static_cast<std::uint32_t>(p.row_stride),
         static_cast<std::uint32_t>(o.row_stride)});
}

}

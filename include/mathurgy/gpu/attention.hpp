#pragma once
#include <mathurgy/gpu/gemm.hpp>
#include <bit>
#include <cmath>

namespace mathurgy::gpu {

// Materialized FP32 attention: softmax(scale*Q*K^T)*V.
// One [first,last) uint32 interval per query, with 0<=first<=last<=keys.
// Mask producer owns this invariant. Finite inputs, dot intermediates
// and scaled logits; exponential underflow is allowed. Empty intervals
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
    const auto q=queries.layout(), k=keys.layout(), v=values.layout(),
               p=probabilities.layout(), o=output.layout();
    if (!q.cols || !v.cols || q.cols!=k.cols || k.rows!=v.rows ||
        p.rows!=q.rows || p.cols!=k.rows || o.rows!=q.rows || o.cols!=v.cols ||
        q.rows>65535 || k.rows>65535 || q.cols>65535 || v.cols>65535 ||
        intervals.size()!=2*q.rows || !(scale>0.f && std::isnormal(scale)))
        throw std::invalid_argument("invalid attention extent or scale");
    validate_matrix_indexing(queries); validate_matrix_indexing(keys);
    validate_matrix_indexing(values); validate_matrix_indexing(probabilities);
    validate_matrix_indexing(output);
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

}

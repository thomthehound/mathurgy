#pragma once
#include <mathurgy/gpu/matrix_view.hpp>
#include <mathurgy/gpu/scan.hpp>

namespace mathurgy::gpu {

namespace detail {
template<class Buffer>
void validate_overlap_extent(matrix_view<float,Buffer> state, std::uint32_t head,
                             matrix_view<float,Buffer> output) {
    const auto s=state.layout(), o=output.layout();
    if (!s.rows || s.rows>65535u*256 || s.cols!=2 || head>=s.rows ||
        o.cols!=2 || o.rows>s.rows)
        throw std::invalid_argument("invalid overlap-add extent");
    validate_matrix_indexing(state); validate_matrix_indexing(output);
}
}

// State rows store weighted numerator and coverage in a circular buffer
// of one frame's length. Initialize logical state to zero. Each call adds
// samples*weights and weights, then retires output.rows leading samples.
// Weights are finite and nonnegative; arithmetic is finite normal or zero.
// Output columns are normalized sample and coverage; uncovered samples are
// (0,0). Retired state is cleared. Advance head by output.rows modulo the
// frame length after recording. Calls affecting one state execute in order;
// independent streams own distinct state. Live bindings are disjoint.
// The caller guarantees no subsequent frame contributes to retired samples.
template<class Device,class Pipeline,class Buffer>
void overlap_add(Device& device,Pipeline& pipeline,
                 buffer_view<float,Buffer> samples,buffer_view<float,Buffer> weights,
                 matrix_view<float,Buffer> state,std::uint32_t head,
                 matrix_view<float,Buffer> output) {
    detail::validate_overlap_extent(state,head,output);
    const auto s=state.layout(), o=output.layout();
    if (samples.size()!=s.rows || weights.size()!=s.rows || !o.rows)
        throw std::invalid_argument("invalid overlap-add frame");
    const buffer_range<Buffer> reads[]{samples.bytes(),weights.bytes()},
        writes[]{state.bytes(),output.bytes()};
    device.dispatch(pipeline,{scan_tiles(static_cast<std::uint32_t>(s.rows))},reads,writes,
        {static_cast<std::uint32_t>(s.rows),head,static_cast<std::uint32_t>(o.rows),
         static_cast<std::uint32_t>(s.row_stride),static_cast<std::uint32_t>(o.row_stride),0,0,0});
}

// Retire a caller-selected prefix of the retained tail without adding a
// frame. Coverage and normalization follow overlap_add. The caller owns
// the logical stream extent; no padding is implicitly published.
template<class Device,class Pipeline,class Buffer>
void overlap_retire(Device& device,Pipeline& pipeline,matrix_view<float,Buffer> state,
                    std::uint32_t head,matrix_view<float,Buffer> output) {
    detail::validate_overlap_extent(state,head,output);
    const auto s=state.layout(), o=output.layout();
    if (!o.rows) return;
    const buffer_range<Buffer> writes[]{state.bytes(),output.bytes()};
    device.dispatch(pipeline,{scan_tiles(static_cast<std::uint32_t>(o.rows))},{},writes,
        {static_cast<std::uint32_t>(s.rows),head,static_cast<std::uint32_t>(o.rows),
         static_cast<std::uint32_t>(s.row_stride),static_cast<std::uint32_t>(o.row_stride),0,0,0});
}

}

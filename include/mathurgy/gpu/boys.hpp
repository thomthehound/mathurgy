#pragma once
#include <mathurgy/gpu/matrix_view.hpp>

namespace mathurgy::gpu {

// Consecutive Boys functions F_m(T), m=0..output.cols-1.
// Resident arguments are finite normal or zero in [0,256];
// the producer owns this domain. Maximum order is 16.
// Negligible term and exponential underflow are permitted.
// Source and destination views are disjoint.
template<class Device,class Pipeline,class Buffer>
void boys(Device& device,Pipeline& pipeline,buffer_view<float,Buffer> arguments,
          matrix_view<float,Buffer> output) {
    const auto o=output.layout();
    if (o.rows!=arguments.size() || o.rows>65535u*128 || !o.cols || o.cols>17)
        throw std::invalid_argument("invalid Boys function extent");
    validate_matrix_indexing(output);
    if (!o.rows) return;
    const buffer_range<Buffer> reads[]{arguments.bytes()},writes[]{output.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>((o.rows+127)/128)},reads,writes,
        {static_cast<std::uint32_t>(o.rows),static_cast<std::uint32_t>(o.cols-1),
         static_cast<std::uint32_t>(o.row_stride),0});
}

}

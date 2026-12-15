#pragma once
#include <mathurgy/gpu/view.hpp>
#include <mathurgy/gpu/runtime.hpp>
#include <bit>
#include <cmath>

namespace mathurgy::gpu {

namespace detail {
inline void validate_burgers_step(std::size_t n,float lambda,float speed) {
    if (n>65535u*256 || !(lambda>0.f && std::isnormal(lambda)) ||
        !(speed>0.f && std::isnormal(speed)) || double(lambda)*speed>1.)
        throw std::invalid_argument("invalid Burgers step extent or CFL");
}
}

// Periodic finite-volume Euler step for f(u)=u*u/2.
// speed bounds abs(u) throughout the step, lambda=dt/dx.
// Finite normal or zero arithmetic. Distinct input/output allocations.
template<class Device,class Pipeline,class Buffer>
void burgers_step(Device& device,Pipeline& pipeline,float lambda,float speed,
                  buffer_view<float,Buffer> input,buffer_view<float,Buffer> output) {
    const auto n=input.size();
    detail::validate_burgers_step(n,lambda,speed);
    if (output.size()!=n) throw std::invalid_argument("Burgers step extent mismatch");
    if (!n) return;
    if (input.bytes().allocation_ptr()==output.bytes().allocation_ptr())
        throw std::invalid_argument("Burgers time levels require distinct allocations");
    const buffer_range<Buffer> reads[]{input.bytes()},writes[]{output.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>((n+255)/256)},reads,writes,
        {static_cast<std::uint32_t>(n),std::bit_cast<std::uint32_t>(lambda),
         std::bit_cast<std::uint32_t>(speed),0});
}

// Same discretization, with one resident flux per oriented interface.
// The caller owns the scratch and its lifetime.
template<class Device,class Pipeline,class Buffer>
void burgers_step_materialized(Device& device,Pipeline& flux_pipeline,Pipeline& update_pipeline,
                               float lambda,float speed,buffer_view<float,Buffer> input,
                               buffer_view<float,Buffer> flux,buffer_view<float,Buffer> output) {
    const auto n=input.size();
    detail::validate_burgers_step(n,lambda,speed);
    if (output.size()!=n || flux.size()!=n) throw std::invalid_argument("Burgers flux extent mismatch");
    if (!n) return;
    if (input.bytes().allocation_ptr()==output.bytes().allocation_ptr() ||
        input.bytes().allocation_ptr()==flux.bytes().allocation_ptr() ||
        output.bytes().allocation_ptr()==flux.bytes().allocation_ptr())
        throw std::invalid_argument("Burgers field and flux allocations must be distinct");
    const groups grid{static_cast<std::uint32_t>((n+255)/256)};
    const constants params{static_cast<std::uint32_t>(n),std::bit_cast<std::uint32_t>(lambda),
         std::bit_cast<std::uint32_t>(speed),0};
    const buffer_range<Buffer> flux_reads[]{input.bytes()},flux_writes[]{flux.bytes()};
    device.dispatch(flux_pipeline,grid,flux_reads,flux_writes,params);
    const buffer_range<Buffer> reads[]{input.bytes(),flux.bytes()},writes[]{output.bytes()};
    device.dispatch(update_pipeline,grid,reads,writes,params);
}

}

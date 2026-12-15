#pragma once
#include <mathurgy/gpu/matrix_view.hpp>
#include <mathurgy/gpu/direct_solve.hpp>
#include <bit>

namespace mathurgy::gpu {

namespace detail {
template<class Buffer>
std::uint32_t qr_rows(matrix_view<float,Buffer> a,matrix_view<float,Buffer> tau) {
    const auto l=a.layout(),t=tau.layout();
    if (!t.rows || t.rows>65535 || l.rows%t.rows || l.cols!=t.cols ||
        !l.cols || l.cols>32 || l.rows/t.rows<l.cols || l.rows/t.rows>128)
        throw std::invalid_argument("invalid batched QR extent");
    validate_matrix_indexing(a);
    validate_matrix_indexing(tau);
    return static_cast<std::uint32_t>(l.rows/t.rows);
}
}

// Batched real Householder QR (m >= n, m <= 128, n <= 32).
// Matrices are stacked by rows, with independent positive row pitches;
// tau contains one row per matrix. R occupies the upper triangle, and
// the strict lower trapezoid stores reflector tails (leading entry 1).
// Zero columns produce identity reflectors; QR does not determine rank.
// Finite normal or zero operands and representable FP32 results required.
template<class Device,class Pipeline,class Buffer>
void qr_factor(Device& device,Pipeline& pipeline,matrix_view<float,Buffer> a,
               matrix_view<float,Buffer> tau) {
    const auto m=detail::qr_rows(a,tau);
    const auto l=a.layout(),t=tau.layout();
    if (a.bytes().allocation_ptr()==tau.bytes().allocation_ptr())
        throw std::invalid_argument("QR factor and reflector coefficients must be distinct");
    const buffer_range<Buffer> writes[]{a.bytes(),tau.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>(t.rows)},{},writes,
        {m,static_cast<std::uint32_t>(l.cols),static_cast<std::uint32_t>(l.row_stride),
         static_cast<std::uint32_t>(t.row_stride)});
}

enum class orthogonal_action { q, transpose };

// Apply Q or Q^T to a batch of independently pitched multiple RHS matrices.
// The packed factor and tau are read-only; B is overwritten in place.
// No explicit Q or workspace is required.
template<class Device,class Pipeline,class Buffer>
void qr_apply(Device& device,Pipeline& pipeline,matrix_view<float,Buffer> a,
              matrix_view<float,Buffer> tau,matrix_view<float,Buffer> b,
              orthogonal_action action) {
    const auto m=detail::qr_rows(a,tau);
    const auto l=a.layout(),t=tau.layout(),r=b.layout();
    if (r.rows!=l.rows || r.cols>65535 ||
        (action!=orthogonal_action::q && action!=orthogonal_action::transpose))
        throw std::invalid_argument("invalid QR application extent or action");
    if (!r.cols) return;
    validate_matrix_indexing(b);
    if (b.bytes().allocation_ptr()==a.bytes().allocation_ptr() ||
        b.bytes().allocation_ptr()==tau.bytes().allocation_ptr())
        throw std::invalid_argument("QR RHS must be distinct");
    const buffer_range<Buffer> reads[]{a.bytes(),tau.bytes()},writes[]{b.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>(r.cols),static_cast<std::uint32_t>(t.rows)},
        reads,writes,{m,static_cast<std::uint32_t>(l.cols),static_cast<std::uint32_t>(l.row_stride),
                     static_cast<std::uint32_t>(t.row_stride),static_cast<std::uint32_t>(r.row_stride),
                     static_cast<std::uint32_t>(action==orthogonal_action::transpose),0,0});
}

// Solve min ||A X - B|| using a previously factored tall or square A.
// Each batch publishes no_invalid_pivot or the first rejected R diagonal.
// The caller chooses a relative diagonal cutoff in [0,1); this is not
// rank-revealing QR. A rejected batch leaves every RHS element unchanged.
// On success the first n rows contain X; remaining rows retain the
// orthogonal residual coordinates. No explicit Q or global scratch.
template<class Device,class Pipeline,class Buffer>
void qr_least_squares(Device& device,Pipeline& validate,Pipeline& solve,
                      matrix_view<float,Buffer> a,matrix_view<float,Buffer> tau,
                      matrix_view<float,Buffer> b,buffer_view<std::uint32_t,Buffer> status,
                      float relative_cutoff) {
    const auto m=detail::qr_rows(a,tau);
    const auto l=a.layout(),t=tau.layout(),r=b.layout();
    if (r.rows!=l.rows || r.cols>65535 || status.size()!=t.rows ||
        !(relative_cutoff>=0.f && relative_cutoff<1.f))
        throw std::invalid_argument("invalid QR solve extent or cutoff");
    validate_matrix_indexing(b);
    const auto owner=status.bytes().allocation_ptr();
    if (owner==a.bytes().allocation_ptr() || owner==tau.bytes().allocation_ptr() ||
        owner==b.bytes().allocation_ptr() ||
        (r.cols && (b.bytes().allocation_ptr()==a.bytes().allocation_ptr() ||
                    b.bytes().allocation_ptr()==tau.bytes().allocation_ptr())))
        throw std::invalid_argument("QR solve allocations must be distinct");
    const auto n=static_cast<std::uint32_t>(l.cols),pitch=static_cast<std::uint32_t>(l.row_stride);
    const buffer_range<Buffer> factor_reads[]{a.bytes()},status_writes[]{status.bytes()};
    device.dispatch(validate,{static_cast<std::uint32_t>((t.rows+127)/128)},factor_reads,status_writes,
        {m,n,pitch,static_cast<std::uint32_t>(t.rows),std::bit_cast<std::uint32_t>(relative_cutoff),0,0,0});
    if (!r.cols) return;
    const buffer_range<Buffer> reads[]{a.bytes(),tau.bytes(),status.bytes()},writes[]{b.bytes()};
    device.dispatch(solve,{static_cast<std::uint32_t>(r.cols),static_cast<std::uint32_t>(t.rows)},
        reads,writes,{m,n,pitch,static_cast<std::uint32_t>(t.row_stride),
                     static_cast<std::uint32_t>(r.row_stride),1,0,0});
}

}

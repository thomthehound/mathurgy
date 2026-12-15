#pragma once
#include <mathurgy/gpu/periodic_bins.hpp>
#include <array>
#include <bit>
#include <cmath>

namespace mathurgy::gpu {

struct periodic_pair_parameters {
    periodic_cell_grid grid;
    std::array<float,3> periods;
    float cutoff, stiffness;
};

// Orthorhombic minimum-image pairs. For r < cutoff,
// U = stiffness/2 * (cutoff^2 - r^2)^2; otherwise U = 0.
// Each original particle row receives force xyz, half its incident energy,
// and half its incident virial xx, yy, zz, xy, xz, yz (d outer F).
// Summing the energy and virial columns counts each unordered pair once.
// Positions are wrapped fractional coordinates; the sorted keys, incidence
// and offsets describe these same positions. Each particle appears once.
// Cutoff is strictly less than half each period and each cell width.
// Intermediate arithmetic is finite normal or zero. Output is disjoint
// from inputs; no pair storage, allocation, initialization or host wait.
template<class Device, class Pipeline, class Buffer>
void periodic_pairs_full(Device& device, Pipeline& pipeline, periodic_pair_parameters parameters,
                         matrix_view<float,Buffer> positions,
                         buffer_view<std::uint32_t,Buffer> sorted_keys,
                         buffer_view<std::uint32_t,Buffer> incidence,
                         buffer_view<std::uint32_t,Buffer> offsets,
                         matrix_view<float,Buffer> output) {
    const auto cells=parameters.grid.cells();
    const auto g=parameters.grid;
    const auto l=parameters.periods;
    const float r=parameters.cutoff, k=parameters.stiffness, r2=r*r;
    if (!(r>0 && std::isnormal(r) && std::isnormal(r2) && k>0 && std::isnormal(k)))
        throw std::invalid_argument("invalid periodic pair parameters");
    const std::array<std::uint32_t,3> dims{g.x,g.y,g.z};
    for (unsigned c=0;c<3;++c)
        if (!(l[c]>0 && std::isnormal(l[c]) && 2.0*r<l[c] &&
              double(r)*dims[c]<l[c]))
            throw std::invalid_argument("periodic pair cutoff exceeds cell or minimum-image extent");
    const auto p=positions.layout(), o=output.layout();
    if (p.cols!=3 || o.cols!=10 || p.rows!=o.rows || p.rows>65535u*256 ||
        sorted_keys.size()!=p.rows || incidence.size()!=p.rows || offsets.size()!=cells+1)
        throw std::invalid_argument("invalid periodic pair extent");
    validate_matrix_indexing(positions); validate_matrix_indexing(output);
    if (!p.rows) return;
    const auto n=static_cast<std::uint32_t>(p.rows);
    const buffer_range<Buffer> reads[]{positions.bytes(),sorted_keys.bytes(),incidence.bytes(),offsets.bytes()},
        writes[]{output.bytes()};
    device.dispatch(pipeline,{scan_tiles(n)},reads,writes,
        {n,static_cast<std::uint32_t>(p.row_stride),static_cast<std::uint32_t>(o.row_stride),g.x,
         g.y,g.z,std::bit_cast<std::uint32_t>(l[0]),std::bit_cast<std::uint32_t>(l[1]),
         std::bit_cast<std::uint32_t>(l[2]),std::bit_cast<std::uint32_t>(r2),
         std::bit_cast<std::uint32_t>(k),0});
}

}

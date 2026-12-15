#pragma once
#include <mathurgy/gpu/matrix_view.hpp>
#include <mathurgy/gpu/scan.hpp>
#include <array>
#include <bit>
#include <cmath>

namespace mathurgy::gpu {

// One velocity-Verlet half kick followed by a drift. Velocities and forces
// are Cartesian; positions are wrapped fractional coordinates. Positive
// finite inverse masses are supplied per row. The force view contains xyz
// in its first three columns (it may also contain energy and virial).
// All live views are disjoint. Intermediate arithmetic is finite normal
// or zero. The caller rebuilds spatial incidence and evaluates the new
// forces after the drift, then applies the second half kick.
template<class Device,class Pipeline,class Buffer>
void periodic_kick_drift(Device& device,Pipeline& pipeline,
                         matrix_view<float,Buffer> positions,
                         matrix_view<float,Buffer> velocities,
                         matrix_view<float,Buffer> forces,
                         buffer_view<float,Buffer> inverse_masses,
                         std::array<float,3> periods,float dt) {
    const auto p=positions.layout(),v=velocities.layout(),f=forces.layout();
    if (p.cols!=3 || v.cols!=3 || f.cols<3 || p.rows!=v.rows || p.rows!=f.rows ||
        p.rows!=inverse_masses.size() || p.rows>65535u*256 ||
        !(dt>0 && std::isnormal(dt*.5f)))
        throw std::invalid_argument("invalid periodic kick-drift extent or step");
    for (float l:periods)
        if (!(l>0 && std::isnormal(l) && std::isnormal(dt/l)))
            throw std::invalid_argument("invalid periodic drift scale");
    validate_matrix_indexing(positions); validate_matrix_indexing(velocities);
    validate_matrix_indexing(forces);
    if (!p.rows) return;
    const auto n=static_cast<std::uint32_t>(p.rows);
    const buffer_range<Buffer> reads[]{forces.bytes(),inverse_masses.bytes()},
        writes[]{velocities.bytes(),positions.bytes()};
    device.dispatch(pipeline,{scan_tiles(n)},reads,writes,
        {n,static_cast<std::uint32_t>(v.row_stride),static_cast<std::uint32_t>(f.row_stride),
         std::bit_cast<std::uint32_t>(dt*.5f),static_cast<std::uint32_t>(p.row_stride),
         std::bit_cast<std::uint32_t>(dt/periods[0]),std::bit_cast<std::uint32_t>(dt/periods[1]),
         std::bit_cast<std::uint32_t>(dt/periods[2])});
}

// Complete the velocity-Verlet step with forces at the new positions.
// Same velocity, force and mass contract as periodic_kick_drift.
template<class Device,class Pipeline,class Buffer>
void periodic_kick(Device& device,Pipeline& pipeline,matrix_view<float,Buffer> velocities,
                   matrix_view<float,Buffer> forces,buffer_view<float,Buffer> inverse_masses,
                   float dt) {
    const auto v=velocities.layout(),f=forces.layout();
    if (v.cols!=3 || f.cols<3 || v.rows!=f.rows || v.rows!=inverse_masses.size() ||
        v.rows>65535u*256 || !(dt>0 && std::isnormal(dt*.5f)))
        throw std::invalid_argument("invalid periodic kick extent or step");
    validate_matrix_indexing(velocities); validate_matrix_indexing(forces);
    if (!v.rows) return;
    const auto n=static_cast<std::uint32_t>(v.rows);
    const buffer_range<Buffer> reads[]{forces.bytes(),inverse_masses.bytes()},
        writes[]{velocities.bytes()};
    device.dispatch(pipeline,{scan_tiles(n)},reads,writes,
        {n,static_cast<std::uint32_t>(v.row_stride),static_cast<std::uint32_t>(f.row_stride),
         std::bit_cast<std::uint32_t>(dt*.5f)});
}

}

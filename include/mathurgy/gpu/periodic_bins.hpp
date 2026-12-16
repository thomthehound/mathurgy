#pragma once
#include <mathurgy/gpu/matrix_view.hpp>
#include <mathurgy/gpu/scan.hpp>

namespace mathurgy::gpu {

// X-contiguous periodic cell IDs. The grid is independent of the physical
// period; coordinates are wrapped fractional binary32 values in [0,1).
struct periodic_cell_grid {
    std::uint32_t x, y, z;

    std::uint32_t cells() const {
        if (!x || !y || !z || x>65535 || y>65535/x || z>65535/(x*y))
            throw std::invalid_argument("invalid periodic cell grid");
        return x*y*z;
    }
};

// Produce one key and original row index per position. Classification is
// floor(exact binary32 coordinate * integer cell count), not rounded FP32
// multiplication. The producer guarantees wrapped coordinates (signed zero
// accepted). All writable views are disjoint. Stable key/payload sorting
// followed by CSR offsets constructs resident incidence without a host wait.
template<class Device, class Pipeline, class Buffer>
void periodic_bin_keys(Device& device, Pipeline& pipeline, periodic_cell_grid grid,
                       matrix_view<float,Buffer> positions,
                       buffer_view<std::uint32_t,Buffer> keys,
                       buffer_view<std::uint32_t,Buffer> indices) {
    grid.cells();
    const auto p=positions.layout();
    if (p.cols!=3 || p.rows>65535u*256 || keys.size()!=p.rows || indices.size()!=p.rows)
        throw std::invalid_argument("invalid periodic bin extent");
    validate_matrix_indexing(positions);
    if (!p.rows) return;
    const auto n=static_cast<std::uint32_t>(p.rows);
    const buffer_range<Buffer> reads[]{positions.bytes()}, writes[]{keys.bytes(),indices.bytes()};
    device.dispatch(pipeline,{scan_tiles(n)},reads,writes,
        {n,static_cast<std::uint32_t>(p.row_stride),grid.x,grid.y,grid.z,0,0,0});
}

}

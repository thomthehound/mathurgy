#pragma once
#include <mathurgy/gpu/periodic_bins.hpp>
#include <mathurgy/gpu/fill.hpp>
#include <array>
#include <bit>
#include <cmath>

namespace mathurgy::gpu {

struct periodic_pair_parameters {
    periodic_cell_grid grid;
    std::array<float,3> periods;
    float cutoff, stiffness;
};

inline std::uint32_t validate_periodic_pairs(periodic_pair_parameters parameters) {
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
    return cells;
}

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
// The parallel schedule uses 32 lanes per destination and a local reduction
// tree. Select the matching pipeline explicitly; no additional storage.
template<unsigned Lanes=1, class Device, class Pipeline, class Buffer>
void periodic_pairs_full(Device& device, Pipeline& pipeline, periodic_pair_parameters parameters,
                         matrix_view<float,Buffer> positions,
                         buffer_view<std::uint32_t,Buffer> sorted_keys,
                         buffer_view<std::uint32_t,Buffer> incidence,
                         buffer_view<std::uint32_t,Buffer> offsets,
                         matrix_view<float,Buffer> output) {
    const auto cells=validate_periodic_pairs(parameters);
    const auto g=parameters.grid;
    const auto l=parameters.periods;
    const float r2=parameters.cutoff*parameters.cutoff, k=parameters.stiffness;
    const auto p=positions.layout(), o=output.layout();
    if (p.cols!=3 || o.cols!=10 || p.rows!=o.rows || p.rows>65535u*256 ||
        sorted_keys.size()!=p.rows || incidence.size()!=p.rows || offsets.size()!=cells+1)
        throw std::invalid_argument("invalid periodic pair extent");
    validate_matrix_indexing(positions); validate_matrix_indexing(output);
    if (!p.rows) return;
    const auto n=static_cast<std::uint32_t>(p.rows);
    const buffer_range<Buffer> reads[]{positions.bytes(),sorted_keys.bytes(),incidence.bytes(),offsets.bytes()},
        writes[]{output.bytes()};
    static_assert(Lanes==1 || Lanes==32);
    const auto tiles=Lanes==1?scan_tiles(n):(n+3)/4;
    const groups launch=tiles<=65535u?groups{tiles}:groups{256,(tiles+255)/256};
    device.dispatch(pipeline,launch,reads,writes,
        {n,static_cast<std::uint32_t>(p.row_stride),static_cast<std::uint32_t>(o.row_stride),g.x,
         g.y,g.z,std::bit_cast<std::uint32_t>(l[0]),std::bit_cast<std::uint32_t>(l[1]),
         std::bit_cast<std::uint32_t>(l[2]),std::bit_cast<std::uint32_t>(r2),
         std::bit_cast<std::uint32_t>(k),0});
}

// Stable half-pair topology, ordered by sorted source slot then neighbor
// traversal, with original source index < destination index for each pair.
// Count and emit use the same FP32 minimum-image cutoff predicate. Positions
// and cell incidence must remain unchanged until both passes complete.
// counts and prefixes have one element per sorted slot, total one element.
// Endpoints are interleaved uint32 pairs; the tail remains untouched.
// If total exceeds capacity, no endpoints are written; total is the required
// capacity, and consumers must reject the entire topology. No truncated list.
// At most 92682 particles guarantees the unordered pair total fits uint32.
template<class Device, class Pipeline, class Buffer>
void periodic_pairs_half(Device& device, Pipeline& count, Pipeline& emit,
                         Pipeline& scan, Pipeline& add, Pipeline& fill,
                         exclusive_scan<Device>* prefix_scan,
                         periodic_pair_parameters parameters,
                         matrix_view<float,Buffer> positions,
                         buffer_view<std::uint32_t,Buffer> sorted_keys,
                         buffer_view<std::uint32_t,Buffer> incidence,
                         buffer_view<std::uint32_t,Buffer> offsets,
                         buffer_view<std::uint32_t,Buffer> counts,
                         buffer_view<std::uint32_t,Buffer> prefixes,
                         buffer_view<std::uint32_t,Buffer> total,
                         buffer_view<std::uint32_t,Buffer> endpoints) {
    const auto cells=validate_periodic_pairs(parameters);
    const auto p=positions.layout();
    if (p.cols!=3 || p.rows>92682 || sorted_keys.size()!=p.rows ||
        incidence.size()!=p.rows || offsets.size()!=cells+1 ||
        counts.size()!=p.rows || prefixes.size()!=p.rows || total.size()!=1 ||
        endpoints.size()%2 || endpoints.size()>UINT32_MAX ||
        (p.rows && (!prefix_scan || !endpoints.size())))
        throw std::invalid_argument("invalid periodic half-pair extent");
    validate_matrix_indexing(positions);
    if (!p.rows) {
        fill32(device,fill,total,0u);
        return;
    }
    // The existing scan operates on complete allocations.
    const auto whole=[](auto view)->Buffer& {
        const auto bytes=view.bytes();
        auto& allocation=bytes.allocation();
        if (bytes.offset() || bytes.size()!=allocation.size())
            throw std::invalid_argument("periodic half-pair scan requires whole buffers");
        return allocation;
    };
    auto& count_buffer=whole(counts);
    auto& prefix_buffer=whole(prefixes);
    auto& total_buffer=whole(total);
    const auto n=static_cast<std::uint32_t>(p.rows);
    const auto capacity=static_cast<std::uint32_t>(endpoints.size()/2);
    const auto g=parameters.grid;
    const auto l=parameters.periods;
    const auto record=[&](Pipeline& pipeline, auto reads, auto writes) {
        device.dispatch(pipeline,{scan_tiles(n)},reads,writes,
            {n,static_cast<std::uint32_t>(p.row_stride),capacity,g.x,
             g.y,g.z,std::bit_cast<std::uint32_t>(l[0]),std::bit_cast<std::uint32_t>(l[1]),
             std::bit_cast<std::uint32_t>(l[2]),
             std::bit_cast<std::uint32_t>(parameters.cutoff*parameters.cutoff),
             std::bit_cast<std::uint32_t>(parameters.stiffness),0});
    };
    const buffer_range<Buffer> count_reads[]{positions.bytes(),sorted_keys.bytes(),incidence.bytes(),offsets.bytes()},
        count_writes[]{counts.bytes()};
    record(count,std::span(count_reads),std::span(count_writes));
    prefix_scan->record(scan,add,count_buffer,prefix_buffer,total_buffer);
    const buffer_range<Buffer> emit_reads[]{positions.bytes(),sorted_keys.bytes(),incidence.bytes(),offsets.bytes(),
        prefixes.bytes(),total.bytes()}, emit_writes[]{endpoints.bytes()};
    record(emit,std::span(emit_reads),std::span(emit_writes));
}

// Accumulate each published unordered pair once into caller-initialized
// force/energy/virial rows, with the same column semantics as full traversal.
// Endpoint capacity is distinct from resident total. On insufficient
// capacity no output elements are modified. The caller must reject that
// result using total. Pair endpoints are valid, unique and refer to the
// current positions. Atomic FP32 addition has unspecified summation order.
// Native uint32 compare-exchange implements the portable baseline.
template<class Device, class Pipeline, class Buffer>
void periodic_pairs_atomic(Device& device, Pipeline& pipeline, periodic_pair_parameters parameters,
                           matrix_view<float,Buffer> positions,
                           buffer_view<std::uint32_t,Buffer> endpoints,
                           buffer_view<std::uint32_t,Buffer> total,
                           matrix_view<float,Buffer> output) {
    validate_periodic_pairs(parameters);
    const auto p=positions.layout(), o=output.layout();
    if (p.cols!=3 || o.cols!=10 || p.rows!=o.rows || p.rows>92682 ||
        endpoints.size()%2 || endpoints.size()>UINT32_MAX || total.size()!=1 ||
        (p.rows && !endpoints.size()))
        throw std::invalid_argument("invalid periodic atomic pair extent");
    validate_matrix_indexing(positions); validate_matrix_indexing(output);
    if (!p.rows) return;
    const auto capacity=static_cast<std::uint32_t>(endpoints.size()/2);
    const auto tiles=(capacity-1)/256+1;
    const groups grid=tiles<=65535u ? groups{tiles} : groups{256,(tiles-1)/256+1};
    const auto l=parameters.periods;
    const buffer_range<Buffer> reads[]{positions.bytes(),endpoints.bytes(),total.bytes()},
        writes[]{output.bytes()};
    device.dispatch(pipeline,grid,reads,writes,
        {capacity,static_cast<std::uint32_t>(p.row_stride),static_cast<std::uint32_t>(o.row_stride),grid.x,
         std::bit_cast<std::uint32_t>(l[0]),std::bit_cast<std::uint32_t>(l[1]),
         std::bit_cast<std::uint32_t>(l[2]),std::bit_cast<std::uint32_t>(parameters.stiffness),
         std::bit_cast<std::uint32_t>(parameters.cutoff*parameters.cutoff),0,0,0});
}

// Build endpoint incidence for a resident unordered pair population.
// Each entry encodes 2*pair+side. The row offsets omit the terminal offset,
// which is 2*total. The scan total and cursors are scratch. Row ordering is
// unspecified. Endpoints are unique, valid original particle indices.
// Insufficient pair capacity leaves incidence untouched; consumers must
// reject that topology using total. All writable allocations are distinct.
template<class Device, class Pipeline, class Buffer>
void prepare_periodic_incidence(Device& device, Pipeline& count, Pipeline& scatter,
                                Pipeline& scan, Pipeline& add, Pipeline& fill,
                                exclusive_scan<Device>& prefix_scan,
                                buffer_view<std::uint32_t,Buffer> endpoints,
                                buffer_view<std::uint32_t,Buffer> total,
                                Buffer& cursors, Buffer& offsets, Buffer& incidence_total,
                                buffer_view<std::uint32_t,Buffer> incidence) {
    const auto capacity=endpoints.size()/2, n=offsets.size()/4;
    if (!n || n>92682 || offsets.size()!=n*4 || cursors.size()!=offsets.size() ||
        incidence_total.size()!=4 || !capacity || endpoints.size()%2 ||
        endpoints.size()>UINT32_MAX || total.size()!=1 || incidence.size()!=endpoints.size())
        throw std::invalid_argument("invalid periodic incidence extent");
    const auto cap=static_cast<std::uint32_t>(capacity);
    const auto tiles=(cap-1)/256+1;
    const groups grid=tiles<=65535u?groups{tiles}:groups{256,(tiles-1)/256+1};
    const buffer_range<Buffer> topology_reads[]{endpoints.bytes(),total.bytes()},
        count_writes[]{buffer_range<Buffer>(cursors)};
    const auto cursor_view=view<std::uint32_t>(cursors,0,n);
    fill32(device,fill,cursor_view,0u);
    device.dispatch(count,grid,topology_reads,count_writes,{cap,grid.x,0,0});
    prefix_scan.record(scan,add,cursors,offsets,incidence_total);
    fill32(device,fill,cursor_view,0u);
    const buffer_range<Buffer> scatter_reads[]{endpoints.bytes(),total.bytes(),buffer_range<Buffer>(offsets)},
        scatter_writes[]{buffer_range<Buffer>(cursors),incidence.bytes()};
    device.dispatch(scatter,grid,scatter_reads,scatter_writes,{cap,grid.x,0,0});
}

// Evaluate one value row per unordered pair and reduce by endpoint.
// Incidence corresponds to the supplied endpoints and total. Reuse it
// across coefficient changes; rebuild it when pair membership changes.
// The same periodic force, energy and virial contract as full traversal
// applies. One compact ten-component row per pair is sufficient. Output
// is overwritten, except on capacity rejection. All writable views are
// disjoint from each other and live inputs. FP32 reduction order depends
// on the prepared incidence ordering.
template<class Device, class Pipeline, class Buffer>
void periodic_pairs_incidence(Device& device, Pipeline& evaluate, Pipeline& gather,
                              periodic_pair_parameters parameters,
                              matrix_view<float,Buffer> positions,
                              buffer_view<std::uint32_t,Buffer> endpoints,
                              buffer_view<std::uint32_t,Buffer> total,
                              buffer_view<std::uint32_t,Buffer> offsets,
                              buffer_view<std::uint32_t,Buffer> incidence,
                              matrix_view<float,Buffer> values,
                              matrix_view<float,Buffer> output) {
    validate_periodic_pairs(parameters);
    const auto p=positions.layout(), o=output.layout(), v=values.layout();
    const auto capacity=endpoints.size()/2;
    if (p.cols!=3 || o.cols!=10 || p.rows!=o.rows || p.rows>92682 ||
        endpoints.size()%2 || capacity>UINT32_MAX/10 || total.size()!=1 ||
        offsets.size()!=p.rows || incidence.size()!=endpoints.size() ||
        v.rows!=capacity || v.cols!=10 || v.row_stride!=10 || (p.rows && !capacity))
        throw std::invalid_argument("invalid periodic pair incidence extent");
    validate_matrix_indexing(positions); validate_matrix_indexing(output);
    validate_matrix_indexing(values);
    if (!p.rows) return;
    const auto n=static_cast<std::uint32_t>(p.rows), cap=static_cast<std::uint32_t>(capacity);
    const auto tiles=(cap-1)/256+1;
    const groups grid=tiles<=65535u?groups{tiles}:groups{256,(tiles-1)/256+1};
    const auto l=parameters.periods;
    const buffer_range<Buffer> evaluate_reads[]{positions.bytes(),endpoints.bytes(),total.bytes()},
        evaluate_writes[]{values.bytes()};
    device.dispatch(evaluate,grid,evaluate_reads,evaluate_writes,
        {cap,static_cast<std::uint32_t>(p.row_stride),10,grid.x,
         std::bit_cast<std::uint32_t>(l[0]),std::bit_cast<std::uint32_t>(l[1]),
         std::bit_cast<std::uint32_t>(l[2]),std::bit_cast<std::uint32_t>(parameters.stiffness),
         std::bit_cast<std::uint32_t>(parameters.cutoff*parameters.cutoff),0,0,0});
    const buffer_range<Buffer> gather_reads[]{values.bytes(),offsets.bytes(),
        incidence.bytes(),total.bytes()}, gather_writes[]{output.bytes()};
    const groups rows=n<=65535u?groups{n,3}:groups{256,3,(n+255)/256};
    device.dispatch(gather,rows,gather_reads,gather_writes,
        {n,cap,static_cast<std::uint32_t>(o.row_stride),0});
}

}

#pragma once
#include <mathurgy/gpu/fill.hpp>
#include <mathurgy/gpu/kernels.hpp>
#include <span>
#include <algorithm>
#include <limits>

namespace mathurgy::gpu {

enum class indexed_operation : std::uint32_t { sum, minimum, maximum };

inline std::uint32_t indexed_identity(indexed_operation op) {
    switch (op) {
    case indexed_operation::sum: case indexed_operation::maximum: return 0;
    case indexed_operation::minimum: return UINT32_MAX;
    }
    throw std::invalid_argument("invalid indexed reduction operation");
}

inline float indexed_fp32_identity(indexed_operation op) {
    switch (op) {
    case indexed_operation::sum: return 0.f;
    case indexed_operation::minimum: return std::numeric_limits<float>::infinity();
    case indexed_operation::maximum: return -std::numeric_limits<float>::infinity();
    }
    throw std::invalid_argument("invalid indexed reduction operation");
}

// Stable destination incidence. Caller owns all storage; offsets are
// relative to incidence, whose entries index the original value population.
// Outputs must not overlap keys or each other. Failure leaves outputs unspecified.
inline void prepare_indexed(std::span<const std::uint32_t> keys,
                            std::span<std::uint32_t> offsets,
                            std::span<std::uint32_t> incidence) {
    if (offsets.empty() || offsets.size()-1>65535 || keys.size()>65535u*256 ||
        incidence.size()!=keys.size())
        throw std::invalid_argument("invalid indexed topology extent");
    std::fill(offsets.begin(),offsets.end(),0u);
    for (auto key : keys) {
        if (key>=offsets.size()-1) throw std::invalid_argument("indexed destination out of range");
        ++offsets[key+1];
    }
    for (std::size_t i=1;i<offsets.size();++i) offsets[i]+=offsets[i-1];
    for (std::uint32_t i=0;i<keys.size();++i)
        incidence[offsets[keys[i]]++]=i;
    for (std::size_t i=offsets.size()-1;i>0;--i) offsets[i]=offsets[i-1];
    offsets[0]=0;
}

// Split each destination's incidence into contiguous tiles of at most 1024
// entries. Empty destinations have no tiles. The schedule is independent of
// coefficient values. Caller owns the exact output extents.
inline constexpr std::uint32_t indexed_tile_width = 1024;

inline std::size_t indexed_tile_count(std::span<const std::uint32_t> offsets) {
    if (offsets.empty() || offsets.size()-1>65535 || offsets.front()!=0 ||
        offsets.back()>65535u*256)
        throw std::invalid_argument("invalid indexed tile topology");
    std::size_t tiles=0;
    for (std::size_t i=1;i<offsets.size();++i) {
        if (offsets[i]<offsets[i-1]) throw std::invalid_argument("nonmonotone indexed offsets");
        const auto count=offsets[i]-offsets[i-1];
        tiles+=(count+indexed_tile_width-1)/indexed_tile_width;
    }
    return tiles;
}

inline void prepare_indexed_tiles(std::span<const std::uint32_t> offsets,
                                  std::span<std::uint32_t> tile_offsets,
                                  std::span<std::uint32_t> destination_tiles) {
    if (tile_offsets.size()!=indexed_tile_count(offsets)+1 ||
        destination_tiles.size()!=offsets.size())
        throw std::invalid_argument("invalid indexed tile schedule extent");
    std::uint32_t tile=0;
    tile_offsets[0]=0;
    destination_tiles[0]=0;
    for (std::size_t i=1;i<offsets.size();++i) {
        for (auto first=offsets[i-1];first<offsets[i];) {
            first+=std::min(indexed_tile_width,offsets[i]-first);
            tile_offsets[++tile]=first;
        }
        destination_tiles[i]=tile;
    }
}

// Native uint32 accumulation into caller-initialized destinations.
// Sum is modulo 2^32; min/max use unsigned ordering. Unreferenced
// destinations remain unchanged. Producer guarantees keys < output.size()
// and disjoint writable storage. No allocation, initialization or wait.
// Select indexed_atomic_uint for direct publication or indexed_atomic_local_uint
// for bounded workgroup-local aggregation with direct publication of collisions.
template<class Device, class Pipeline, class Buffer>
void indexed_accumulate(Device& device, Pipeline& atomic, indexed_operation op,
                        buffer_view<std::uint32_t, Buffer> keys,
                        buffer_view<std::uint32_t, Buffer> values,
                        buffer_view<std::uint32_t, Buffer> output) {
    indexed_identity(op);
    if (keys.size()!=values.size() || keys.size()>65535u*256 ||
        output.size()>65535 || (keys.size() && !output.size()))
        throw std::invalid_argument("invalid indexed accumulation extent");
    if (!keys.size()) return;
    const buffer_range<Buffer> reads[]{keys.bytes(),values.bytes()}, writes[]{output.bytes()};
    device.dispatch(atomic,{static_cast<std::uint32_t>((keys.size()+255)/256)},reads,writes,
                    {static_cast<std::uint32_t>(keys.size()),static_cast<std::uint32_t>(op),0,0});
}

// Destination-owned reduction over prepared incidence. Overwrites every
// destination, including empty segments (identity). The producer guarantees
// monotone offsets beginning at zero and ending at incidence.size(), and
// incidence indices within values. Values and topology are borrowed independently.
// Each incidence contributes once; repeated source indices contribute repeatedly.
// Select indexed_gather_uint or indexed_gather_fp32 to match T.
// FP32 sum uses ordinary finite normal/zero arithmetic; no overflow or
// nonzero subnormal intermediates. Each lane sums its strided entries in
// incidence order, then a fixed radix-2 tree combines lanes.
// FP32 extrema compare binary32 encodings in numerical order, including
// subnormals, infinities and -0 < +0. NaNs are outside the input domain.
// Empty min/max use +infinity/-infinity respectively.
template<class Device, class Pipeline, class T, class Buffer>
    requires (std::is_same_v<T,std::uint32_t> || std::is_same_v<T,float>)
void indexed_reduce(Device& device, Pipeline& gather, Pipeline& fill, indexed_operation op,
                    buffer_view<T, Buffer> values, buffer_view<std::uint32_t, Buffer> offsets,
                    buffer_view<std::uint32_t, Buffer> incidence, buffer_view<T, Buffer> output) {
    const T identity=[&] {
        if constexpr (std::is_same_v<T,float>) return indexed_fp32_identity(op);
        else return indexed_identity(op);
    }();
    // The tiled schedule can have more groups than the destination count.
    if (output.size()>65535u*256 || offsets.size()!=output.size()+1 ||
        incidence.size()>65535u*256 || values.size()>65535u*256 ||
        (incidence.size() && (!output.size() || !values.size())))
        throw std::invalid_argument("invalid indexed reduction extent");
    if (!output.size()) return;
    if (!incidence.size()) {
        fill32(device,fill,output,identity);
        return;
    }
    const buffer_range<Buffer> reads[]{values.bytes(),offsets.bytes(),incidence.bytes()}, writes[]{output.bytes()};
    const auto count=static_cast<std::uint32_t>(output.size());
    const groups grid=count<=65535u ? groups{count} : groups{256,(count+255)/256};
    device.dispatch(gather,grid,reads,writes,
                    {static_cast<std::uint32_t>(op),count,grid.x,0});
}

// Two-pass prepared reduction: gather bounded incidence tiles, then reduce
// contiguous partials by destination. Tile offsets and destination tile
// offsets are produced together by prepare_indexed_tiles. Scratch is a
// caller-owned typed view, one element per tile. All writable views are
// disjoint from inputs. The FP32 order is the fixed tree within each tile
// followed by the same tree over tile partials.
template<class Device, class Pipeline, class T, class Buffer>
    requires (std::is_same_v<T,std::uint32_t> || std::is_same_v<T,float>)
void indexed_reduce_tiled(Device& device, Pipeline& gather, Pipeline& finish, Pipeline& fill,
                          indexed_operation op, buffer_view<T, Buffer> values,
                          buffer_view<std::uint32_t, Buffer> incidence,
                          buffer_view<std::uint32_t, Buffer> tile_offsets,
                          buffer_view<std::uint32_t, Buffer> destination_tiles,
                          buffer_view<T, Buffer> partial, buffer_view<T, Buffer> output) {
    const T identity=[&] {
        if constexpr (std::is_same_v<T,float>) return indexed_fp32_identity(op);
        else return indexed_identity(op);
    }();
    if (output.size()>65535 || destination_tiles.size()!=output.size()+1 ||
        tile_offsets.size()!=partial.size()+1 ||
        (bool(partial.size())!=bool(incidence.size())) ||
        (partial.size() && !output.size()))
        throw std::invalid_argument("invalid indexed tile reduction extent");
    if (!output.size()) return;
    if (!partial.size()) {
        fill32(device,fill,output,identity);
        return;
    }
    indexed_reduce(device,gather,fill,op,values,tile_offsets,incidence,partial);
    const auto count=static_cast<std::uint32_t>(output.size());
    const buffer_range<Buffer> reads[]{partial.bytes(),destination_tiles.bytes()}, writes[]{output.bytes()};
    device.dispatch(finish,{count},reads,writes,{static_cast<std::uint32_t>(op),count,count,0});
}

// Value and original source index of each non-NaN FP32 extremum. Equal
// encodings select the lowest source index, independent of incidence order.
// Empty destinations publish the scalar identity and UINT32_MAX; a real
// infinity wins over that empty identity. Writable ranges must be disjoint.
template<class Device, class Pipeline, class Buffer>
void indexed_arg_reduce(Device& device, Pipeline& gather, Pipeline& fill, indexed_operation op,
                        buffer_view<float, Buffer> values,
                        buffer_view<std::uint32_t, Buffer> offsets,
                        buffer_view<std::uint32_t, Buffer> incidence,
                        buffer_view<float, Buffer> output,
                        buffer_view<std::uint32_t, Buffer> arguments) {
    if (op!=indexed_operation::minimum && op!=indexed_operation::maximum)
        throw std::invalid_argument("indexed argument reduction requires an extremum");
    if (output.size()!=arguments.size() || output.size()>65535u*256 ||
        offsets.size()!=output.size()+1 || incidence.size()>65535u*256 ||
        values.size()>65535u*256 || (incidence.size() && (!output.size() || !values.size())))
        throw std::invalid_argument("invalid indexed argument reduction extent");
    if (!output.size()) return;
    if (!incidence.size()) {
        fill32(device,fill,output,indexed_fp32_identity(op));
        fill32(device,fill,arguments,UINT32_MAX);
        return;
    }
    const buffer_range<Buffer> reads[]{values.bytes(),offsets.bytes(),incidence.bytes()},
        writes[]{output.bytes(),arguments.bytes()};
    const auto count=static_cast<std::uint32_t>(output.size());
    const groups grid=count<=65535u ? groups{count} : groups{256,(count+255)/256};
    device.dispatch(gather,grid,reads,writes,{static_cast<std::uint32_t>(op),count,grid.x,0});
}

// Partial values and arguments are caller-owned, one pair per incidence tile.
// Final publication retains original source indices, not tile ordinals.
template<class Device, class Pipeline, class Buffer>
void indexed_arg_reduce_tiled(Device& device, Pipeline& gather, Pipeline& finish, Pipeline& fill,
                              indexed_operation op, buffer_view<float, Buffer> values,
                              buffer_view<std::uint32_t, Buffer> incidence,
                              buffer_view<std::uint32_t, Buffer> tile_offsets,
                              buffer_view<std::uint32_t, Buffer> destination_tiles,
                              buffer_view<float, Buffer> partial_values,
                              buffer_view<std::uint32_t, Buffer> partial_arguments,
                              buffer_view<float, Buffer> output,
                              buffer_view<std::uint32_t, Buffer> arguments) {
    if (op!=indexed_operation::minimum && op!=indexed_operation::maximum)
        throw std::invalid_argument("indexed argument reduction requires an extremum");
    if (output.size()!=arguments.size() || output.size()>65535 ||
        destination_tiles.size()!=output.size()+1 ||
        partial_values.size()!=partial_arguments.size() ||
        tile_offsets.size()!=partial_values.size()+1 ||
        (bool(partial_values.size())!=bool(incidence.size())) ||
        (partial_values.size() && !output.size()))
        throw std::invalid_argument("invalid indexed argument tile extent");
    if (!output.size()) return;
    if (!partial_values.size()) {
        fill32(device,fill,output,indexed_fp32_identity(op));
        fill32(device,fill,arguments,UINT32_MAX);
        return;
    }
    indexed_arg_reduce(device,gather,fill,op,values,tile_offsets,incidence,partial_values,partial_arguments);
    const auto count=static_cast<std::uint32_t>(output.size());
    const buffer_range<Buffer> reads[]{partial_values.bytes(),destination_tiles.bytes(),partial_arguments.bytes()},
        writes[]{output.bytes(),arguments.bytes()};
    device.dispatch(finish,{count},reads,writes,{static_cast<std::uint32_t>(op),count,count,0});
}

// Componentwise FP32 sum of pitched rows over prepared incidence. Each
// occurrence contributes once. Finite normal/zero arithmetic, no overflow
// or nonzero subnormal intermediates. Empty rows overwrite with +0.
// The producer owns topology invariants; writable views are disjoint.
// Each component uses 32 strided lane sums followed by a fixed radix-2 tree.
template<class Device, class Pipeline, class Buffer>
void indexed_vector_sum(Device& device, Pipeline& gather, Pipeline& fill,
                        matrix_view<float,Buffer> values,
                        buffer_view<std::uint32_t,Buffer> offsets,
                        buffer_view<std::uint32_t,Buffer> incidence,
                        matrix_view<float,Buffer> output) {
    const auto a=values.layout(), b=output.layout();
    if (a.cols!=b.cols || b.cols>65535u*4 || b.rows>65535u*256 ||
        a.rows>65535u*256 || offsets.size()!=b.rows+1 ||
        incidence.size()>65535u*256 || (incidence.size() && (!a.rows || !b.rows)))
        throw std::invalid_argument("invalid indexed vector sum extent");
    validate_matrix_indexing(values); validate_matrix_indexing(output);
    if (!b.rows || !b.cols) return;
    if (!incidence.size()) {
        fill32(device,fill,output,0.f);
        return;
    }
    const auto rows=static_cast<std::uint32_t>(b.rows);
    const auto columns=static_cast<std::uint32_t>((b.cols+3)/4);
    const groups grid=rows<=65535u ? groups{rows,columns} : groups{256,columns,(rows+255)/256};
    const buffer_range<Buffer> reads[]{values.bytes(),offsets.bytes(),incidence.bytes()}, writes[]{output.bytes()};
    device.dispatch(gather,grid,reads,writes,{rows,static_cast<std::uint32_t>(b.cols),
        static_cast<std::uint32_t>(a.row_stride),static_cast<std::uint32_t>(b.row_stride)});
}

// One caller-owned partial row per incidence tile. Both passes use the
// componentwise sum tree; rounding may differ from the direct schedule.
template<class Device, class Pipeline, class Buffer>
void indexed_vector_sum_tiled(Device& device, Pipeline& gather, Pipeline& finish, Pipeline& fill,
                              matrix_view<float,Buffer> values,
                              buffer_view<std::uint32_t,Buffer> incidence,
                              buffer_view<std::uint32_t,Buffer> tile_offsets,
                              buffer_view<std::uint32_t,Buffer> destination_tiles,
                              matrix_view<float,Buffer> partial,
                              matrix_view<float,Buffer> output) {
    const auto a=values.layout(), p=partial.layout(), b=output.layout();
    if (a.cols!=b.cols || p.cols!=b.cols || b.cols>65535u*4 || b.rows>65535 ||
        destination_tiles.size()!=b.rows+1 || tile_offsets.size()!=p.rows+1 ||
        (bool(p.rows)!=bool(incidence.size())) || (p.rows && !b.rows))
        throw std::invalid_argument("invalid indexed vector tile extent");
    validate_matrix_indexing(output);
    indexed_vector_sum(device,gather,fill,values,tile_offsets,incidence,partial);
    if (!b.rows || !b.cols) return;
    if (!p.rows) {
        fill32(device,fill,output,0.f);
        return;
    }
    const auto rows=static_cast<std::uint32_t>(b.rows);
    const buffer_range<Buffer> reads[]{partial.bytes(),destination_tiles.bytes()}, writes[]{output.bytes()};
    device.dispatch(finish,{rows,static_cast<std::uint32_t>((b.cols+3)/4)},reads,writes,
        {rows,static_cast<std::uint32_t>(b.cols),static_cast<std::uint32_t>(p.row_stride),
         static_cast<std::uint32_t>(b.row_stride)});
}

}

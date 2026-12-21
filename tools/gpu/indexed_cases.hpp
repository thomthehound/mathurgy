#pragma once
#include <mathurgy/gpu/indexed.hpp>
#include <mathurgy/gpu/periodic_bins.hpp>
#include <mathurgy/gpu/periodic_pairs.hpp>
#include <mathurgy/gpu/csr.hpp>
#include <mathurgy/gpu/sort.hpp>
#include <optional>
#include <mathurgy/gpu/storage.hpp>
#include "fp32_reduction_cases.hpp"
#include "periodic_trajectory_cases.hpp"
#include "overlap_add_cases.hpp"
#include <array>
#include <numeric>
#include <bit>

namespace mathurgy::qualification {

struct indexed_fixture {
    std::vector<std::uint32_t> keys, values, offsets, incidence, tile_offsets, destination_tiles;

    indexed_fixture(unsigned n, unsigned destinations, unsigned pattern)
        : keys(n),values(n),offsets(destinations+1),incidence(n) {
        for (unsigned i=0;i<n;++i) {
            const auto mixed=(i*0x9e3779b9u)^(i>>7);
            keys[i]=pattern==0 ? 0u : pattern==1 ? mixed%destinations :
                pattern==2 ? (i%8 ? 0u : mixed%destinations) : (i&1u)*256u;
            values[i]=i==0 ? UINT32_MAX : i==1 ? 0u : (i+1)*0xf1234567u;
        }
        gpu::prepare_indexed(keys,offsets,incidence);
        tile_offsets.resize(gpu::indexed_tile_count(offsets)+1);
        destination_tiles.resize(offsets.size());
        gpu::prepare_indexed_tiles(offsets,tile_offsets,destination_tiles);
    }

    std::vector<std::uint32_t> expected(gpu::indexed_operation op, std::uint32_t seed) const {
        std::vector<std::uint32_t> result(offsets.size()-1,seed);
        for (std::size_t i=0;i<keys.size();++i) {
            auto& dst=result[keys[i]];
            if (op==gpu::indexed_operation::sum) dst+=values[i];
            else if (op==gpu::indexed_operation::minimum) dst=std::min(dst,values[i]);
            else dst=std::max(dst,values[i]);
        }
        return result;
    }
};

template<class Device, class Pipeline>
void qualify_indexed(Device& device, const std::filesystem::path& shaders, Pipeline& fill) {
    using gpu::memory;
    using op=gpu::indexed_operation;
    auto atomic=device.create_pipeline(gpu::kernel::indexed_atomic_uint,shaders);
    auto local=device.create_pipeline(gpu::kernel::indexed_atomic_local_uint,shaders);
    auto gather=device.create_pipeline(gpu::kernel::indexed_gather_uint,shaders);
    auto fp=device.create_pipeline(gpu::kernel::indexed_gather_fp32,shaders);
    auto finish=device.create_pipeline(gpu::kernel::indexed_finish_uint,shaders);
    auto fp_finish=device.create_pipeline(gpu::kernel::indexed_finish_fp32,shaders);
    auto arg_fp=device.create_pipeline(gpu::kernel::indexed_arg_fp32,shaders);
    auto arg_finish=device.create_pipeline(gpu::kernel::indexed_arg_finish_fp32,shaders);
    const auto upload=[&](const auto& values) {
        using T=typename std::decay_t<decltype(values)>::value_type;
        auto host=gpu::allocate<T>(device,values.size(),memory::upload);
        auto resident=gpu::allocate<T>(device,values.size(),memory::device);
        if (!values.empty()) {
            host.write(values);
            device.begin(); gpu::copy(device,host.view(),resident.view()); device.submit();
        }
        return resident;
    };
    for (unsigned n : {0u,1u,257u,1025u,65537u}) for (unsigned pattern : {0u,1u,2u,3u}) {
        constexpr unsigned destinations=257;
        const indexed_fixture data(n,destinations,pattern);
        // Verify stable incidence independently, including empty rows.
        std::vector<unsigned> next(data.offsets.begin(),data.offsets.end());
        if (data.offsets.front()!=0 || data.offsets.back()!=n ||
            !std::is_sorted(data.offsets.begin(),data.offsets.end()))
            throw std::runtime_error("indexed topology offsets mismatch");
        for (unsigned i=0;i<n;++i) {
            const auto key=data.keys[i];
            if (next[key]>=data.offsets[key+1] || data.incidence[next[key]++]!=i)
                throw std::runtime_error("indexed topology order mismatch");
        }
        for (unsigned j=0;j<destinations;++j)
            if (next[j]!=data.offsets[j+1])
                throw std::runtime_error("indexed topology count mismatch");
        auto keys=upload(data.keys),values=upload(data.values);
        auto offsets=upload(data.offsets),incidence=upload(data.incidence);
        auto tiles=upload(data.tile_offsets),destinations_tiles=upload(data.destination_tiles);
        auto partial=gpu::allocate<std::uint32_t>(device,data.tile_offsets.size()-1,memory::device);
        const auto start=device.storage_alignment()/sizeof(std::uint32_t);
        constexpr std::uint32_t guard=0xdeadbeefu;
        std::vector<std::uint32_t> initial(start+destinations+3,guard),actual(initial.size());
        auto seed=upload(initial);
        auto out=gpu::allocate<std::uint32_t>(device,initial.size(),memory::device);
        auto read=gpu::allocate<std::uint32_t>(device,initial.size(),memory::readback);
        auto logical=out.view(start,destinations);
        for (auto operation : {op::sum,op::minimum,op::maximum}) {
            for (unsigned schedule : {0u,1u,2u,3u}) {
                const bool atomic_path=schedule==0 || schedule==3;
                const auto initial_value=atomic_path?0x80000000u:gpu::indexed_identity(operation);
                auto expected=data.expected(operation,initial_value);
                if (atomic_path && operation==op::sum)
                    for (std::size_t i=0;i<data.keys.size();++i) expected[data.keys[i]]+=data.values[i];
                device.begin();
                gpu::copy(device,seed.view(),out.view());
                if (atomic_path) {
                    gpu::fill32(device,fill,logical,initial_value);
                    auto& pipeline=schedule==0?atomic:local;
                    gpu::indexed_accumulate(device,pipeline,operation,keys.view(),values.view(),logical);
                    gpu::indexed_accumulate(device,pipeline,operation,keys.view(),values.view(),logical);
                } else if (schedule==1) {
                    gpu::indexed_reduce(device,gather,fill,operation,values.view(),offsets.view(),incidence.view(),logical);
                } else {
                    gpu::indexed_reduce_tiled(device,gather,finish,fill,operation,values.view(),incidence.view(),
                                              tiles.view(),destinations_tiles.view(),partial.view(),logical);
                }
                gpu::copy(device,out.view(),read.view()); device.submit(); read.read(actual);
                auto full=initial;
                std::copy(expected.begin(),expected.end(),full.begin()+start);
                if (actual!=full) throw std::runtime_error("indexed integer result or guard mismatch");
            }
        }
        // Refresh values without rebuilding or uploading the topology.
        if (n) {
            auto full=initial;
            // Start destination counts at zero, preserving the allocation guards.
            std::fill_n(full.begin()+start,destinations,0u);
            for (auto key : data.keys) full[start+key]+=7u;
            device.begin();
            gpu::fill32(device,fill,values.view(),7u);
            gpu::indexed_reduce_tiled(device,gather,finish,fill,op::sum,values.view(),incidence.view(),
                                      tiles.view(),destinations_tiles.view(),partial.view(),logical);
            gpu::copy(device,out.view(),read.view()); device.submit(); read.read(actual);
            if (actual!=full) throw std::runtime_error("indexed coefficient refresh mismatch");
        }
        // Cancellation and non-dyadic values; compare against independent FP64 sums.
        std::vector<float> input(n);
        std::vector<double> sums(destinations),magnitude(destinations);
        std::vector<unsigned> terms(destinations);
        for (unsigned i=0;i<n;++i) {
            input[i]=i%4==0 ? 16777216.f : i%4==2 ? -16777216.f : float(int(i%17)-8)/13.f;
            auto key=data.keys[i];
            sums[key]+=input[i]; magnitude[key]+=std::abs(double(input[i])); ++terms[key];
        }
        auto fv=upload(input);
        auto fo=gpu::allocate<float>(device,destinations,memory::device);
        auto fr=gpu::allocate<float>(device,destinations,memory::readback);
        std::vector<float> observed(destinations);
        auto fp_partial=gpu::allocate<float>(device,data.tile_offsets.size()-1,memory::device);
        for (bool tiled : {false,true}) {
            device.begin();
            gpu::fill32(device,fill,fo.view(),12345.f);
            if (tiled)
                gpu::indexed_reduce_tiled(device,fp,fp_finish,fill,op::sum,fv.view(),incidence.view(),
                                          tiles.view(),destinations_tiles.view(),fp_partial.view(),fo.view());
            else gpu::indexed_reduce(device,fp,fill,op::sum,fv.view(),offsets.view(),incidence.view(),fo.view());
            gpu::copy(device,fo.view(),fr.view()); device.submit(); fr.read(observed);
            for (unsigned j=0;j<destinations;++j) {
                const auto tile_count=data.destination_tiles[j+1]-data.destination_tiles[j];
                const auto depth=tiled ? (std::min(terms[j],gpu::indexed_tile_width)+127)/128+7+
                                         (tile_count+127)/128+7 : (terms[j]+127)/128+7;
                const double error=std::abs(double(observed[j])-sums[j]);
                if (!std::isfinite(error) || error>fp32_reduction_bound(depth,terms[j],magnitude[j]))
                    throw std::runtime_error("indexed FP32 sum mismatch");
            }
        }
    }
    // Extrema preserve encodings independently of the arithmetic mode.
    // Repeated sources, all-empty lists, signed zeros, subnormals,
    // infinities and long segments cross both reduction levels.
    {
        constexpr std::array<std::uint32_t,16> bits{
            0xff800000u,0xbf800000u,0x80000001u,0x80000000u,
            0u,1u,0x3f800000u,0x7f800000u,0xc0000000u,0x40000000u,
            0x00800000u,0x80800000u,0xff800000u,0x7f800000u,0x3f800000u,0xbf800000u};
        const auto key=[](std::uint32_t b) { return b&0x80000000u?~b:b^0x80000000u; };
        std::vector<float> input;
        for (auto b:bits) input.push_back(std::bit_cast<float>(b));
        auto values=upload(input);
        for (bool empty:{false,true}) {
            std::vector<std::uint32_t> incidence;
            std::vector<std::uint32_t> offsets{0};
            if (!empty) {
                for (unsigned i:{3u,4u,3u,4u}) incidence.push_back(i);
            }
            offsets.push_back(static_cast<std::uint32_t>(incidence.size()));
            if (!empty) {
                for (unsigned i:{2u,3u,4u,5u}) incidence.push_back(i);
            }
            offsets.push_back(static_cast<std::uint32_t>(incidence.size()));
            if (!empty)
                for (unsigned i=0;i<3073;++i) incidence.push_back(static_cast<unsigned>(bits.size()-1-i%bits.size()));
            offsets.push_back(static_cast<std::uint32_t>(incidence.size()));
            if (!empty)
                for (unsigned i:{1u,8u,11u}) incidence.push_back(i);
            offsets.push_back(static_cast<std::uint32_t>(incidence.size()));
            offsets.push_back(offsets.back());
            // An actual infinity must retain its argument even when it equals the identity.
            if (!empty) for (unsigned i:{13u,7u,13u}) incidence.push_back(i);
            offsets.push_back(static_cast<std::uint32_t>(incidence.size()));
            if (!empty) for (unsigned i:{12u,0u,12u}) incidence.push_back(i);
            offsets.push_back(static_cast<std::uint32_t>(incidence.size()));
            // The lowest source index occurs only in the final tile.
            if (!empty) {
                incidence.insert(incidence.end(),2048,14u);
                incidence.push_back(6u);
            }
            offsets.push_back(static_cast<std::uint32_t>(incidence.size()));
            std::vector<std::uint32_t> tiles(gpu::indexed_tile_count(offsets)+1),dt(offsets.size());
            gpu::prepare_indexed_tiles(offsets,tiles,dt);
            auto ids=upload(incidence),off=upload(offsets),to=upload(tiles),dest=upload(dt);
            auto partial=gpu::allocate<float>(device,tiles.size()-1,memory::device);
            auto partial_args=gpu::allocate<std::uint32_t>(device,tiles.size()-1,memory::device);
            const auto count=offsets.size()-1;
            const auto start=std::max<std::size_t>(1,device.storage_alignment()/sizeof(float));
            std::vector<float> seed(start+count+3,-12345.f),actual(seed.size());
            auto initial=upload(seed);
            auto result=gpu::allocate<float>(device,seed.size(),memory::device);
            auto read=gpu::allocate<float>(device,seed.size(),memory::readback);
            std::vector<std::uint32_t> arg_seed(seed.size(),0xdeadbeefu),arg_actual(seed.size());
            auto arg_initial=upload(arg_seed);
            auto args=gpu::allocate<std::uint32_t>(device,seed.size(),memory::device);
            auto arg_read=gpu::allocate<std::uint32_t>(device,seed.size(),memory::readback);
            for (auto operation:{op::minimum,op::maximum}) {
                auto expected=seed;
                auto expected_args=arg_seed;
                for (std::size_t d=0;d<count;++d) {
                    auto b=operation==op::minimum?0x7f800000u:0xff800000u;
                    for (auto i=offsets[d];i<offsets[d+1];++i) {
                        const auto x=bits[incidence[i]];
                        if (operation==op::minimum?key(x)<key(b):key(x)>key(b)) b=x;
                    }
                    expected[start+d]=std::bit_cast<float>(b);
                    auto arg=UINT32_MAX;
                    for (auto i=offsets[d];i<offsets[d+1];++i)
                        if (bits[incidence[i]]==b) arg=std::min(arg,incidence[i]);
                    expected_args[start+d]=arg;
                }
                for (bool tiled:{false,true}) {
                    device.begin(); gpu::copy(device,initial.view(),result.view());
                    auto logical=result.view(start,count);
                    if (tiled)
                        gpu::indexed_reduce_tiled(device,fp,fp_finish,fill,operation,values.view(),
                            ids.view(),to.view(),dest.view(),partial.view(),logical);
                    else gpu::indexed_reduce(device,fp,fill,operation,values.view(),off.view(),ids.view(),logical);
                    gpu::copy(device,result.view(),read.view()); device.submit(); read.read(actual);
                    for (std::size_t i=0;i<actual.size();++i)
                        if (std::bit_cast<std::uint32_t>(actual[i])!=std::bit_cast<std::uint32_t>(expected[i]))
                            throw std::runtime_error("indexed FP32 extrema encoding or guard mismatch");

                    device.begin();
                    gpu::copy(device,initial.view(),result.view());
                    gpu::copy(device,arg_initial.view(),args.view());
                    auto logical_args=args.view(start,count);
                    if (tiled)
                        gpu::indexed_arg_reduce_tiled(device,arg_fp,arg_finish,fill,operation,values.view(),
                            ids.view(),to.view(),dest.view(),partial.view(),partial_args.view(),logical,logical_args);
                    else gpu::indexed_arg_reduce(device,arg_fp,fill,operation,values.view(),off.view(),ids.view(),
                                                logical,logical_args);
                    gpu::copy(device,result.view(),read.view());
                    gpu::copy(device,args.view(),arg_read.view());
                    device.submit(); read.read(actual); arg_read.read(arg_actual);
                    if (arg_actual!=expected_args)
                        throw std::runtime_error("indexed FP32 extremum argument or guard mismatch");
                    for (std::size_t i=0;i<actual.size();++i)
                        if (std::bit_cast<std::uint32_t>(actual[i])!=std::bit_cast<std::uint32_t>(expected[i]))
                            throw std::runtime_error("indexed FP32 argument extremum encoding or guard mismatch");
                }
            }
        }
        std::cout << "Indexed FP32 extrema: signed zeros, subnormals, infinities, empty identities and tiled incidence passed\n";
        std::cout << "Indexed FP32 arguments: source ties, infinity identities, cross-tile winners and guards passed\n";
    }
    // Pitched vector rows reuse incidence across independent coefficient updates.
    {
        auto vector_gather=device.create_pipeline(gpu::kernel::indexed_vector_fp32,shaders);
        auto vector_finish=device.create_pipeline(gpu::kernel::indexed_vector_finish_fp32,shaders);
        struct shape { unsigned n, destinations, cols, pattern; };
        for (auto [n,rows,cols,pattern]:{
            shape{0,7,3,0}, shape{1,7,1,0}, shape{3073,7,3,0},
            shape{4097,257,17,2}, shape{257,257,96,1},
            shape{66560,65535,3,4}}) {
            std::vector<std::uint32_t> keys(n),offsets(rows+1),incidence(n);
            for (unsigned i=0;i<n;++i) {
                const auto mixed=(i*0x9e3779b9u)^(i>>7);
                keys[i]=pattern==0?0u:pattern==1?mixed%rows:
                    pattern==2?(i%8?0u:mixed%rows):1u+(i-1026)%(rows-1);
                if (pattern==4 && i<1026) keys[i]=0;
            }
            gpu::prepare_indexed(keys,offsets,incidence);
            if (n>1 && offsets[1]>1) incidence[1]=incidence[0];
            std::vector<std::uint32_t> tiles(gpu::indexed_tile_count(offsets)+1),dt(offsets.size());
            gpu::prepare_indexed_tiles(offsets,tiles,dt);
            if (pattern==4 && tiles.size()!=65537)
                throw std::runtime_error("indexed vector tile grid extent mismatch");
            auto ids=upload(incidence),off=upload(offsets),to=upload(tiles),dest=upload(dt);
            const auto start=std::max<std::size_t>(1,device.storage_alignment()/sizeof(float));
            const row_major_layout a{n,cols,cols+3}, b{rows,cols,cols+5},
                p{tiles.size()-1,cols,cols+1};
            constexpr float guard=-12345.f;
            std::vector<float> input(start+a.span_size()+3,guard),seed(start+b.span_size()+3,guard),
                actual(seed.size()),partial_seed(start+p.span_size()+3,guard),partial_actual(partial_seed.size());
            auto values=upload(input),initial=upload(seed),partial_initial=upload(partial_seed);
            auto output=gpu::allocate<float>(device,seed.size(),memory::device);
            auto read=gpu::allocate<float>(device,seed.size(),memory::readback);
            auto partial=gpu::allocate<float>(device,partial_seed.size(),memory::device);
            auto partial_read=gpu::allocate<float>(device,partial_seed.size(),memory::readback);
            auto av=values.matrix(a,start), bv=output.matrix(b,start), pv=partial.matrix(p,start);
            for (unsigned pass=0;pass<2;++pass) {
                for (unsigned i=0;i<n;++i)
                    for (unsigned c=0;c<cols;++c) {
                        const auto v=int((i*13u+c*7u+pass*5u)%31u)-15;
                        input[start+i*a.row_stride+c]=pass?float(v)/13.f:float(v)/8.f;
                    }
                auto update=upload(input);
                std::vector<double> expected(std::size_t(rows)*cols),magnitude(expected.size());
                for (unsigned r=0;r<rows;++r)
                    for (auto j=offsets[r];j<offsets[r+1];++j)
                        for (unsigned c=0;c<cols;++c) {
                            const auto v=double(input[start+incidence[j]*a.row_stride+c]);
                            expected[r*cols+c]+=v;
                            magnitude[r*cols+c]+=std::abs(v);
                        }
                for (bool tiled:{false,true}) {
                    device.begin();
                    gpu::copy(device,update.view(),values.view());
                    gpu::copy(device,initial.view(),output.view());
                    if (tiled) {
                        gpu::copy(device,partial_initial.view(),partial.view());
                        gpu::indexed_vector_sum_tiled(device,vector_gather,vector_finish,fill,av,ids.view(),
                            to.view(),dest.view(),pv,bv);
                        gpu::copy(device,partial.view(),partial_read.view());
                    } else gpu::indexed_vector_sum(device,vector_gather,fill,av,off.view(),ids.view(),bv);
                    gpu::copy(device,output.view(),read.view()); device.submit(); read.read(actual);
                    if (tiled) partial_read.read(partial_actual);
                    double max_error=0, max_fraction=0;
                    for (unsigned r=0;r<rows;++r) {
                        const auto terms=offsets[r+1]-offsets[r], tile_count=dt[r+1]-dt[r];
                        const auto depth=tiled?(std::min(terms,gpu::indexed_tile_width)+31)/32+5+
                            (tile_count+31)/32+5:(terms+31)/32+5;
                        for (unsigned c=0;c<cols;++c) {
                            const auto i=r*cols+c;
                            const auto error=std::abs(double(actual[start+r*b.row_stride+c])-expected[i]);
                            const auto bound=fp32_reduction_bound(depth,terms,magnitude[i]);
                            if (!std::isfinite(error) || error>(pass?bound:0.0))
                                throw std::runtime_error("indexed vector sum mismatch");
                            max_error=std::max(max_error,error);
                            if (bound>0) max_fraction=std::max(max_fraction,error/bound);
                        }
                    }
                    const auto check_guards=[&](const auto& data,row_major_layout layout) {
                        for (std::size_t i=0;i<data.size();++i)
                            if ((i<start || i>=start+layout.span_size() ||
                                 (i-start)%layout.row_stride>=layout.cols) && data[i]!=guard)
                                throw std::runtime_error("indexed vector sum guard mismatch");
                    };
                    check_guards(actual,b);
                    if (tiled) check_guards(partial_actual,p);
                    std::cout << "Indexed FP32 vector sum: " << n << " entries, " << rows
                              << " destinations, width " << cols << ", "
                              << (tiled?"tiled":"direct") << ", " << (pass?"bounded":"exact")
                              << ", maximum absolute error " << max_error
                              << ", maximum bound fraction " << max_fraction << '\n';
                }
            }
        }
    }
    // Rebuild device incidence for changing periodic positions and consume
    // it in the same recording. The CPU oracle uses exact binary64 products.
    {
        auto bin=device.create_pipeline(gpu::kernel::periodic_bin_keys,shaders);
        auto network=device.create_pipeline(gpu::kernel::sort_network_uint,shaders);
        auto rank=device.create_pipeline(gpu::kernel::radix_rank_uint,shaders);
        auto scatter=device.create_pipeline(gpu::kernel::radix_scatter_uint,shaders);
        auto scan=device.create_pipeline(gpu::kernel::scan_uint,shaders);
        auto add=device.create_pipeline(gpu::kernel::scan_add_uint,shaders);
        auto offset_kernel=device.create_pipeline(gpu::kernel::csr_offsets,shaders);
        auto vector_gather=device.create_pipeline(gpu::kernel::indexed_vector_fp32,shaders);
        struct shape { unsigned n; gpu::periodic_cell_grid grid; };
        for (auto [n,grid]:{shape{0,{3,5,7}},shape{1,{1,1,1}},shape{255,{3,5,7}},
                           shape{257,{7,11,13}},shape{65537,{65535,1,1}}}) {
            const auto cells=grid.cells();
            const auto start=std::max<std::size_t>(1,device.storage_alignment()/sizeof(float));
            const row_major_layout pl{n,3,5}, vl{n,3}, ol{cells,3};
            std::vector<float> pos(start+pl.span_size()+3,-12345.f), input(vl.span_size());
            for (unsigned i=0;i<n;++i)
                for (unsigned c=0;c<3;++c) input[3*i+c]=float(int((i+3*c)%17)-8)/8.f;
            auto positions=upload(pos),values=upload(input);
            auto keys=gpu::allocate<std::uint32_t>(device,n,memory::device);
            auto indices=gpu::allocate<std::uint32_t>(device,n,memory::device);
            auto offsets=gpu::allocate<std::uint32_t>(device,cells+1,memory::device);
            auto output=gpu::allocate<float>(device,ol.span_size(),memory::device);
            auto rk=gpu::allocate<std::uint32_t>(device,n,memory::readback);
            auto ri=gpu::allocate<std::uint32_t>(device,n,memory::readback);
            auto ro=gpu::allocate<std::uint32_t>(device,cells+1,memory::readback);
            auto rv=gpu::allocate<float>(device,ol.span_size(),memory::readback);
            std::optional<gpu::radix_sort_uint<Device>> radix;
            if (n>256) radix.emplace(device,n);
            for (unsigned pose=0;pose<3;++pose) {
                const std::array<unsigned,3> dims{grid.x,grid.y,grid.z};
                std::vector<std::uint32_t> expected_keys(n),expected_indices(n),expected_offsets(cells+1),
                    actual_keys(n),actual_indices(n),actual_offsets(cells+1);
                std::vector<float> expected_values(ol.span_size()),actual_values(ol.span_size());
                for (unsigned i=0;i<n;++i) {
                    unsigned key=0,stride=1;
                    for (unsigned c=0;c<3;++c) {
                        const auto dim=dims[c];
                        float x=0;
                        if (pose==0) {
                            // Sample exact grid boundaries and adjacent encodings.
                            if (dim>1) {
                                const auto boundary=1+(i/3+c*17u)%(dim-1);
                                x=float(double(boundary)/dim);
                                if (i%3==0) x=std::nextafter(x,0.f);
                                if (i%3==2) x=std::nextafter(x,1.f);
                            }
                        } else if (pose==1) {
                            x=i%4==0?std::nextafter(1.f,0.f):i%4==1?-0.f:
                                i%4==2?std::numeric_limits<float>::denorm_min():0.5f;
                        } else {
                            x=float((i*73u+c*37u+19u)%65536u)/65536.f;
                        }
                        pos[start+i*pl.row_stride+c]=x;
                        key+=static_cast<unsigned>(double(x)*dim)*stride;
                        stride*=dim;
                    }
                    expected_keys[i]=key;
                    for (unsigned c=0;c<3;++c) expected_values[3*key+c]+=input[3*i+c];
                }
                gpu::prepare_indexed(expected_keys,expected_offsets,expected_indices);
                auto update=upload(pos);
                device.begin();
                gpu::copy(device,update.view(),positions.view());
                gpu::periodic_bin_keys(device,bin,grid,positions.matrix(pl,start),keys.view(),indices.view());
                if (n) {
                    if (radix) radix->record(rank,scan,add,scatter,keys.native(),indices.native(),cells-1);
                    else gpu::sort_network_uint(device,network,n,keys.native(),indices.native());
                    gpu::csr_offsets(device,offset_kernel,cells,n,keys.native(),offsets.native());
                } else gpu::fill32(device,fill,offsets.view(),0u);
                gpu::indexed_vector_sum(device,vector_gather,fill,values.matrix(vl),
                    offsets.view(),indices.view(),output.matrix(ol));
                if (n) {
                    gpu::copy(device,keys.view(),rk.view());
                    gpu::copy(device,indices.view(),ri.view());
                }
                gpu::copy(device,offsets.view(),ro.view());
                gpu::copy(device,output.view(),rv.view());
                device.submit();
                rk.read(actual_keys); ri.read(actual_indices); ro.read(actual_offsets); rv.read(actual_values);
                if (actual_indices!=expected_indices || actual_offsets!=expected_offsets ||
                    actual_values!=expected_values)
                    throw std::runtime_error("periodic bin incidence or resident vector sum mismatch");
                for (unsigned j=0;j<n;++j)
                    if (actual_keys[j]!=expected_keys[expected_indices[j]])
                        throw std::runtime_error("periodic bin key mismatch");
            }
            std::cout << "Periodic bins: " << n << " positions, " << grid.x << 'x' << grid.y << 'x' << grid.z
                      << ", exact boundaries, stable incidence, changing positions and resident sums passed\n";
        }
        // Destination-owned full neighbor evaluation uses the freshly rebuilt
        // bins. A quadratic host oracle is independent of cell traversal.
        auto pairs=device.create_pipeline(gpu::kernel::periodic_pairs_full,shaders);
        auto parallel_pairs=device.create_pipeline(gpu::kernel::periodic_pairs_parallel,shaders);
        auto pair_count=device.create_pipeline(gpu::kernel::periodic_pairs_count,shaders);
        auto pair_emit=device.create_pipeline(gpu::kernel::periodic_pairs_emit,shaders);
        auto pair_atomic=device.create_pipeline(gpu::kernel::periodic_pairs_atomic,shaders);
        auto pair_values=device.create_pipeline(gpu::kernel::periodic_pairs_values,shaders);
        auto incidence_count=device.create_pipeline(gpu::kernel::periodic_incidence_count,shaders);
        auto incidence_scatter=device.create_pipeline(gpu::kernel::periodic_incidence_scatter,shaders);
        auto incidence_sum=device.create_pipeline(gpu::kernel::periodic_incidence_sum,shaders);
        struct pair_shape { unsigned n; gpu::periodic_cell_grid grid; float cutoff; };
        for (auto [n,grid,cutoff]:{pair_shape{0,{1,2,3},1.f},pair_shape{1,{1,2,3},1.f},
                                  pair_shape{2,{1,2,3},1.f},pair_shape{4,{3,5,7},1.f},
                                  pair_shape{257,{3,5,7},1.f},pair_shape{1025,{4,5,7},.75f}}) {
            const gpu::periodic_pair_parameters params{grid,{4.f,6.f,8.f},cutoff,1.25f};
            const auto start=std::max<std::size_t>(1,device.storage_alignment()/sizeof(float));
            const row_major_layout pl{n,3,5}, ol{n,10,13};
            constexpr float guard=-12345.f;
            std::vector<float> pos(start+pl.span_size()+3,guard), seed(start+ol.span_size()+3,guard),
                actual(seed.size());
            auto positions=upload(pos), initial=upload(seed);
            auto keys=gpu::allocate<std::uint32_t>(device,n,memory::device);
            auto indices=gpu::allocate<std::uint32_t>(device,n,memory::device);
            auto offsets=gpu::allocate<std::uint32_t>(device,grid.cells()+1,memory::device);
            auto output=gpu::allocate<float>(device,seed.size(),memory::device);
            auto read=gpu::allocate<float>(device,seed.size(),memory::readback);
            std::optional<gpu::radix_sort_uint<Device>> radix;
            if (n>256) radix.emplace(device,n);
            std::optional<gpu::exclusive_scan<Device>> pair_scan;
            if (n) pair_scan.emplace(device,n);
            const auto capacity=std::max<std::size_t>(1,std::size_t(n)*(n?n-1:0)/2);
            auto counts=gpu::allocate<std::uint32_t>(device,n,memory::device);
            auto prefixes=gpu::allocate<std::uint32_t>(device,n,memory::device);
            auto total_pairs=gpu::allocate<std::uint32_t>(device,1,memory::device);
            auto total_read=gpu::allocate<std::uint32_t>(device,1,memory::readback);
            const auto first=std::max<std::size_t>(1,device.storage_alignment()/sizeof(std::uint32_t));
            const std::vector<std::uint32_t> pair_seed(first+2*capacity+3,UINT32_MAX);
            auto pair_initial=upload(pair_seed);
            auto endpoints=gpu::allocate<std::uint32_t>(device,pair_seed.size(),memory::device);
            auto pair_read=gpu::allocate<std::uint32_t>(device,pair_seed.size(),memory::readback);
            std::vector<std::uint32_t> actual_pairs(pair_seed.size());
            auto endpoint_counts=gpu::allocate<std::uint32_t>(device,std::max(1u,n),memory::device);
            auto endpoint_offsets=gpu::allocate<std::uint32_t>(device,std::max(1u,n),memory::device);
            auto endpoint_total=gpu::allocate<std::uint32_t>(device,1,memory::device);
            auto endpoint_incidence=gpu::allocate<std::uint32_t>(device,2*capacity,memory::device);
            auto interaction_values=gpu::allocate<float>(device,10*capacity,memory::device);
            auto incidence_read=gpu::allocate<std::uint32_t>(device,2*capacity,memory::readback);
            auto offsets_read=gpu::allocate<std::uint32_t>(device,n,memory::readback);
            auto incidence_total_read=gpu::allocate<std::uint32_t>(device,1,memory::readback);
            const auto prepare_incidence=[&](std::size_t cap) {
                if (n) gpu::prepare_periodic_incidence(device,incidence_count,incidence_scatter,
                    scan,add,fill,*pair_scan,endpoints.view(first,2*cap),total_pairs.view(),
                    endpoint_counts.native(),endpoint_offsets.native(),endpoint_total.native(),
                    endpoint_incidence.view(0,2*cap));
            };
            const auto record_incidence=[&](std::size_t cap, gpu::periodic_pair_parameters coefficients) {
                gpu::periodic_pairs_incidence(device,pair_values,incidence_sum,coefficients,
                    positions.matrix(pl,start),endpoints.view(first,2*cap),total_pairs.view(),
                    endpoint_offsets.view(0,n),endpoint_incidence.view(0,2*cap),
                    interaction_values.matrix({cap,10}),output.matrix(ol,start));
            };
            for (unsigned pose=0;pose<2;++pose) {
                for (unsigned i=0;i<n;++i)
                    for (unsigned c=0;c<3;++c) {
                        const auto mixed=(i*0x9e3779b9u)^(i>>7)^((c+1)*0x85ebca6bu);
                        pos[start+i*pl.row_stride+c]=pose?
                            float((mixed>>18)&1023u)/1024.f:
                            float((mixed>>18)&63u)/1024.f;
                    }
                if (n>=2) {
                    for (unsigned c=0;c<3;++c) {
                        pos[start+c]=.0625f; pos[start+pl.row_stride+c]=.0625f;
                    }
                    pos[start+pl.row_stride]=.9375f;
                }
                if (n>=4) {
                    for (unsigned c=0;c<3;++c) {
                        pos[start+2*pl.row_stride+c]=pos[start+c];
                        pos[start+3*pl.row_stride+c]=pos[start+c];
                    }
                    pos[start+3*pl.row_stride]=.3125f;
                }
                if (pose && n==2) pos[start+pl.row_stride]=.3125f;
                using sample=std::array<double,10>;
                std::vector<sample> expected(n),magnitude(n);
                std::vector<unsigned> terms(n);
                std::vector<std::pair<std::uint32_t,std::uint32_t>> expected_pairs;
                for (unsigned i=0;i<n;++i) for (unsigned j=i+1;j<n;++j) {
                    std::array<double,3> delta{},f{};
                    double r2=0;
                    for (unsigned c=0;c<3;++c) {
                        const double x=double(pos[start+i*pl.row_stride+c])-pos[start+j*pl.row_stride+c];
                        delta[c]=(x-std::round(x))*params.periods[c];
                        r2+=delta[c]*delta[c];
                    }
                    const double h=double(cutoff)*cutoff-r2;
                    if (h<=0) continue;
                    for (unsigned c=0;c<3;++c) f[c]=2.0*params.stiffness*h*delta[c];
                    const sample contribution{f[0],f[1],f[2],.25*params.stiffness*h*h,
                        .5*delta[0]*f[0],.5*delta[1]*f[1],.5*delta[2]*f[2],
                        .5*delta[0]*f[1],.5*delta[0]*f[2],.5*delta[1]*f[2]};
                    ++terms[i]; ++terms[j];
                    expected_pairs.emplace_back(i,j);
                    for (unsigned c=0;c<10;++c) {
                        expected[i][c]+=contribution[c];
                        expected[j][c]+=c<3?-contribution[c]:contribution[c];
                        magnitude[i][c]+=std::abs(contribution[c]);
                        magnitude[j][c]+=std::abs(contribution[c]);
                    }
                }
                auto update=upload(pos);
                device.begin();
                gpu::copy(device,update.view(),positions.view());
                gpu::copy(device,initial.view(),output.view());
                gpu::periodic_bin_keys(device,bin,grid,positions.matrix(pl,start),keys.view(),indices.view());
                if (n) {
                    if (radix) radix->record(rank,scan,add,scatter,keys.native(),indices.native(),grid.cells()-1);
                    else gpu::sort_network_uint(device,network,n,keys.native(),indices.native());
                    gpu::csr_offsets(device,offset_kernel,grid.cells(),n,keys.native(),offsets.native());
                } else gpu::fill32(device,fill,offsets.view(),0u);
                gpu::periodic_pairs_full(device,pairs,params,positions.matrix(pl,start),
                    keys.view(),indices.view(),offsets.view(),output.matrix(ol,start));
                gpu::copy(device,output.view(),read.view());
                gpu::copy(device,pair_initial.view(),endpoints.view());
                gpu::periodic_pairs_half(device,pair_count,pair_emit,scan,add,fill,
                    pair_scan?&*pair_scan:nullptr,params,positions.matrix(pl,start),
                    keys.view(),indices.view(),offsets.view(),counts.view(),prefixes.view(),
                    total_pairs.view(),endpoints.view(first,2*capacity));
                gpu::copy(device,total_pairs.view(),total_read.view());
                gpu::copy(device,endpoints.view(),pair_read.view());
                gpu::fill32(device,fill,output.matrix(ol,start),0.f);
                gpu::periodic_pairs_atomic(device,pair_atomic,params,positions.matrix(pl,start),
                    endpoints.view(first,2*capacity),total_pairs.view(),output.matrix(ol,start));
                // Preserve full-traversal readback independently of the atomic output.
                device.submit(); read.read(actual);
                std::array<std::uint32_t,1> actual_count{};
                total_read.read(actual_count); pair_read.read(actual_pairs);
                if (actual_count[0]!=expected_pairs.size())
                    throw std::runtime_error("periodic half-pair count mismatch");
                std::vector<std::pair<std::uint32_t,std::uint32_t>> actual_topology;
                for (std::size_t j=0;j<actual_count[0];++j)
                    actual_topology.emplace_back(actual_pairs[first+2*j],actual_pairs[first+2*j+1]);
                std::sort(actual_topology.begin(),actual_topology.end());
                if (actual_topology!=expected_pairs)
                    throw std::runtime_error("periodic half-pair topology mismatch");
                for (std::size_t j=0;j<actual_pairs.size();++j)
                    if ((j<first || j>=first+2*actual_count[0]) && actual_pairs[j]!=UINT32_MAX)
                        throw std::runtime_error("periodic half-pair tail or guard mismatch");
                const auto verify=[&](const char* schedule) {

                    sample total{},reference_total{},total_bound{};
                    double force_error=0,energy_error=0,virial_error=0;
                    for (unsigned i=0;i<n;++i) for (unsigned c=0;c<10;++c) {
                        const double value=actual[start+i*ol.row_stride+c];
                        const double error=std::abs(value-expected[i][c]);
                        const double bound=terms[i]?4e-6*std::max(1.0,magnitude[i][c])+
                            fp32_reduction_bound(terms[i]+12,terms[i],magnitude[i][c]):0.0;
                        if (!std::isfinite(error) || error>bound)
                            throw std::runtime_error("periodic pair force, energy or virial mismatch");
                        total[c]+=value; reference_total[c]+=expected[i][c]; total_bound[c]+=bound;
                        auto& maximum=c<3?force_error:c==3?energy_error:virial_error;
                        maximum=std::max(maximum,error);
                    }
                    for (unsigned c=0;c<10;++c)
                        if (std::abs(total[c]-(c<3?0.0:reference_total[c]))>total_bound[c]+1e-12)
                            throw std::runtime_error("periodic pair total momentum, energy or virial mismatch");
                    for (std::size_t i=0;i<actual.size();++i)
                        if ((i<start || i>=start+ol.span_size() || (i-start)%ol.row_stride>=ol.cols) &&
                            actual[i]!=guard)
                            throw std::runtime_error("periodic pair output guard mismatch");
                    std::cout << "Periodic " << schedule << " pairs: " << n << " positions, pose " << pose
                              << ", maximum force error " << force_error << ", energy error " << energy_error
                              << ", virial error " << virial_error << ", net force "
                              << std::sqrt(total[0]*total[0]+total[1]*total[1]+total[2]*total[2]) << '\n';
                };
                verify("full");
                device.begin();
                gpu::copy(device,output.view(),read.view());
                device.submit(); read.read(actual);
                verify("atomic");
                device.begin();
                gpu::copy(device,initial.view(),output.view());
                gpu::periodic_pairs_full<32>(device,parallel_pairs,params,positions.matrix(pl,start),
                    keys.view(),indices.view(),offsets.view(),output.matrix(ol,start));
                gpu::copy(device,output.view(),read.view());
                device.submit(); read.read(actual);
                verify("parallel");
                device.begin();
                gpu::copy(device,initial.view(),output.view());
                prepare_incidence(capacity);
                record_incidence(capacity,params);
                if (n) {
                    gpu::copy(device,endpoint_incidence.view(),incidence_read.view());
                    gpu::copy(device,endpoint_offsets.view(),offsets_read.view());
                    gpu::copy(device,endpoint_total.view(),incidence_total_read.view());
                }
                gpu::copy(device,output.view(),read.view());
                device.submit(); read.read(actual);
                verify("incidence");
                if (n) {
                    std::vector<std::uint32_t> entries(2*capacity), row_offsets(n);
                    std::array<std::uint32_t,1> incidence_count_read{};
                    incidence_read.read(entries); offsets_read.read(row_offsets);
                    incidence_total_read.read(incidence_count_read);
                    const auto used=2*actual_count[0];
                    if (incidence_count_read[0]!=used || row_offsets.front()!=0)
                        throw std::runtime_error("periodic incidence total mismatch");
                    std::vector<unsigned char> seen(used);
                    for (unsigned i=0;i<n;++i) {
                        const auto first_entry=row_offsets[i], last_entry=i+1<n?row_offsets[i+1]:used;
                        if (first_entry>last_entry || last_entry>used || last_entry-first_entry!=terms[i])
                            throw std::runtime_error("periodic incidence offset mismatch");
                        for (auto j=first_entry;j<last_entry;++j) {
                            const auto entry=entries[j];
                            if (entry>=used || seen[entry]++ || actual_pairs[first+entry]!=i)
                                throw std::runtime_error("periodic incidence endpoint mismatch");
                        }
                    }
                }
                // Coefficient-only refresh uses the same prepared incidence.
                auto refreshed=params; refreshed.stiffness*=0.5f;
                for (unsigned i=0;i<n;++i) for (unsigned c=0;c<10;++c) {
                    expected[i][c]*=0.5; magnitude[i][c]*=0.5;
                }
                device.begin();
                record_incidence(capacity,refreshed);
                gpu::copy(device,output.view(),read.view());
                device.submit(); read.read(actual);
                verify("incidence refreshed");
                if (actual_count[0]>1) {
                    device.begin();
                    gpu::copy(device,pair_initial.view(),endpoints.view());
                    gpu::periodic_pairs_half(device,pair_count,pair_emit,scan,add,fill,
                        &*pair_scan,params,positions.matrix(pl,start),keys.view(),indices.view(),
                        offsets.view(),counts.view(),prefixes.view(),total_pairs.view(),endpoints.view(first,2));
                    gpu::copy(device,initial.view(),output.view());
                    gpu::periodic_pairs_atomic(device,pair_atomic,params,positions.matrix(pl,start),
                        endpoints.view(first,2),total_pairs.view(),output.matrix(ol,start));
                    prepare_incidence(1);
                    record_incidence(1,params);
                    gpu::copy(device,output.view(),read.view());
                    gpu::copy(device,total_pairs.view(),total_read.view());
                    gpu::copy(device,endpoints.view(),pair_read.view());
                    device.submit();
                    total_read.read(actual_count); pair_read.read(actual_pairs);
                    read.read(actual);
                    if (actual_count[0]!=expected_pairs.size() || actual_pairs!=pair_seed || actual!=seed)
                        throw std::runtime_error("periodic half-pair capacity rejection mismatch");
                }
                std::cout << "Periodic half topology: " << n << " positions, pose " << pose
                          << ", " << actual_count[0] << " pairs, exact incidence and capacity contract passed\n";
            }
        }
    }
    qualify_periodic_trajectory(device,shaders);
    qualify_overlap_add(device,shaders,fill);

    // One long list plus singleton destinations crosses the native X-grid
    // limit. A repeated source index contributes once per incidence entry.
    {
        constexpr unsigned destinations=65535;
        std::vector<std::uint32_t> offsets(destinations+1);
        offsets[0]=0;
        for (unsigned j=1;j<=destinations;++j) offsets[j]=1024u+j;
        std::vector<std::uint32_t> incidence(offsets.back(),0u);
        std::vector<std::uint32_t> tiles(gpu::indexed_tile_count(offsets)+1), destination_tiles(offsets.size());
        gpu::prepare_indexed_tiles(offsets,tiles,destination_tiles);
        if (tiles.size()!=65537 || destination_tiles.back()!=65536)
            throw std::runtime_error("indexed tile grid extent mismatch");
        auto v=upload(std::vector<std::uint32_t>{3});
        auto i=upload(incidence),to=upload(tiles),dt=upload(destination_tiles);
        auto partial=gpu::allocate<std::uint32_t>(device,tiles.size()-1,memory::device);
        auto result=gpu::allocate<std::uint32_t>(device,destinations,memory::device);
        auto read=gpu::allocate<std::uint32_t>(device,destinations,memory::readback);
        std::vector<std::uint32_t> expected(destinations,3u), actual(destinations);
        expected[0]=3u*1025u;
        device.begin();
        gpu::indexed_reduce_tiled(device,gather,finish,fill,op::sum,v.view(),i.view(),
                                  to.view(),dt.view(),partial.view(),result.view());
        gpu::copy(device,result.view(),read.view()); device.submit(); read.read(actual);
        if (actual!=expected) throw std::runtime_error("indexed tiled multirow grid mismatch");
    }
    // Empty destination population is valid only for empty incidence/keys.
    auto empty=gpu::allocate<std::uint32_t>(device,0,memory::device);
    auto offsets=upload(std::vector<std::uint32_t>{0});
    device.begin();
    gpu::indexed_accumulate(device,atomic,op::sum,empty.view(),empty.view(),empty.view());
    gpu::indexed_reduce(device,gather,fill,op::sum,empty.view(),offsets.view(),empty.view(),empty.view());
    device.submit();
    std::cout << "Indexed reductions: accumulation, overwrite, stable incidence, empty domains and guards passed\n";
}

}

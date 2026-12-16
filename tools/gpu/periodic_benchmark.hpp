#pragma once
#include <mathurgy/gpu/periodic_pairs.hpp>
#include <mathurgy/gpu/csr.hpp>
#include <mathurgy/gpu/sort.hpp>

namespace mathurgy::qualification {

template<class Device>
void benchmark_periodic_pairs(Device& device,const std::filesystem::path& shaders,bool full_schedules=false) {
    using gpu::memory;
    auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
    auto bin=device.create_pipeline(gpu::kernel::periodic_bin_keys,shaders);
    auto network=device.create_pipeline(gpu::kernel::sort_network_uint,shaders);
    auto rank=device.create_pipeline(gpu::kernel::radix_rank_uint,shaders);
    auto scan=device.create_pipeline(gpu::kernel::scan_uint,shaders);
    auto add=device.create_pipeline(gpu::kernel::scan_add_uint,shaders);
    auto scatter=device.create_pipeline(gpu::kernel::radix_scatter_uint,shaders);
    auto csr=device.create_pipeline(gpu::kernel::csr_offsets,shaders);
    auto full=device.create_pipeline(gpu::kernel::periodic_pairs_full,shaders);
    auto parallel=device.create_pipeline(gpu::kernel::periodic_pairs_parallel,shaders);
    auto pair_count=device.create_pipeline(gpu::kernel::periodic_pairs_count,shaders);
    auto pair_emit=device.create_pipeline(gpu::kernel::periodic_pairs_emit,shaders);
    auto atomic=device.create_pipeline(gpu::kernel::periodic_pairs_atomic,shaders);
    auto values=device.create_pipeline(gpu::kernel::periodic_pairs_values,shaders);
    auto icount=device.create_pipeline(gpu::kernel::periodic_incidence_count,shaders);
    auto iscatter=device.create_pipeline(gpu::kernel::periodic_incidence_scatter,shaders);
    auto gather=device.create_pipeline(gpu::kernel::periodic_incidence_sum,shaders);
    const gpu::periodic_pair_parameters params{{4,5,7},{4.f,6.f,8.f},.75f,1.25f};
    const auto cells=params.grid.cells();
    using sample=std::array<double,10>;
    for (unsigned n:{64u,257u,1025u}) {
        const unsigned capacity=n*(n-1)/2;
        const row_major_layout pl{n,3}, ol{n,10,13};
        const std::vector<float> seed(ol.span_size()+3,-12345.f);
        auto initial=foundation_upload(device,seed);
        auto output=gpu::allocate<float>(device,seed.size(),memory::device);
        auto read=gpu::allocate<float>(device,seed.size(),memory::readback);
        auto keys=gpu::allocate<std::uint32_t>(device,n,memory::device);
        auto indices=gpu::allocate<std::uint32_t>(device,n,memory::device);
        auto bins=gpu::allocate<std::uint32_t>(device,cells+1,memory::device);
        auto counts=gpu::allocate<std::uint32_t>(device,n,memory::device);
        auto prefixes=gpu::allocate<std::uint32_t>(device,n,memory::device);
        auto total=gpu::allocate<std::uint32_t>(device,1,memory::device);
        auto total_read=gpu::allocate<std::uint32_t>(device,1,memory::readback);
        auto endpoints=gpu::allocate<std::uint32_t>(device,2*capacity,memory::device);
        auto cursors=gpu::allocate<std::uint32_t>(device,n,memory::device);
        auto offsets=gpu::allocate<std::uint32_t>(device,n,memory::device);
        auto incidence_total=gpu::allocate<std::uint32_t>(device,1,memory::device);
        auto incidence=gpu::allocate<std::uint32_t>(device,2*capacity,memory::device);
        auto pair_values=gpu::allocate<float>(device,10*capacity,memory::device);
        gpu::exclusive_scan<Device> prefix(device,n);
        std::optional<gpu::radix_sort_uint<Device>> radix;
        if (n>256) radix.emplace(device,n);
        for (unsigned distribution=0;distribution<2;++distribution) {
            std::vector<float> pos(pl.span_size());
            for (unsigned i=0;i<n;++i)
                for (unsigned c=0;c<3;++c) {
                    const auto mixed=(i*0x9e3779b9u)^(i>>7)^((c+1)*0x85ebca6bu);
                    pos[3*i+c]=float((mixed>>18)&(distribution?1023u:63u))/1024.f;
                }
            std::vector<sample> expected(n), magnitude(n);
            std::vector<unsigned> terms(n);
            unsigned pair_count_ref=0;
            for (unsigned i=0;i<n;++i) for (unsigned j=i+1;j<n;++j) {
                std::array<double,3> delta{},force{};
                double r2=0;
                for (unsigned c=0;c<3;++c) {
                    const double x=double(pos[3*i+c])-pos[3*j+c];
                    delta[c]=(x-std::round(x))*params.periods[c];
                    r2+=delta[c]*delta[c];
                }
                const double h=double(params.cutoff)*params.cutoff-r2;
                if (h<=0) continue;
                for (unsigned c=0;c<3;++c) force[c]=2.*params.stiffness*h*delta[c];
                const sample v{force[0],force[1],force[2],.25*params.stiffness*h*h,
                    .5*delta[0]*force[0],.5*delta[1]*force[1],.5*delta[2]*force[2],
                    .5*delta[0]*force[1],.5*delta[0]*force[2],.5*delta[1]*force[2]};
                ++pair_count_ref; ++terms[i]; ++terms[j];
                for (unsigned c=0;c<10;++c) {
                    expected[i][c]+=v[c]; expected[j][c]+=c<3?-v[c]:v[c];
                    magnitude[i][c]+=std::abs(v[c]); magnitude[j][c]+=std::abs(v[c]);
                }
            }
            auto positions=foundation_upload(device,pos);
            const auto build_bins=[&] {
                gpu::periodic_bin_keys(device,bin,params.grid,positions.matrix(pl),keys.view(),indices.view());
                if (radix) radix->record(rank,scan,add,scatter,keys.native(),indices.native(),cells-1);
                else gpu::sort_network_uint(device,network,n,keys.native(),indices.native());
                gpu::csr_offsets(device,csr,cells,n,keys.native(),bins.native());
            };
            const auto build_pairs=[&] {
                gpu::periodic_pairs_half(device,pair_count,pair_emit,scan,add,fill,&prefix,params,
                    positions.matrix(pl),keys.view(),indices.view(),bins.view(),counts.view(),
                    prefixes.view(),total.view(),endpoints.view());
            };
            const auto build_incidence=[&] {
                gpu::prepare_periodic_incidence(device,icount,iscatter,scan,add,fill,prefix,
                    endpoints.view(),total.view(),cursors.native(),offsets.native(),
                    incidence_total.native(),incidence.view());
            };
            for (unsigned schedule=0;schedule<(full_schedules?2u:3u);++schedule) {
                const bool parallel_full=full_schedules && schedule==1;
                const bool half=!full_schedules && schedule!=0;
                const auto prepare_topology=[&] {
                    build_bins();
                    if (half) build_pairs();
                    if (schedule==2) build_incidence();
                };
                for (unsigned rebuild=0;rebuild<2;++rebuild) {
                    if (!rebuild) {
                        device.begin(); prepare_topology(); device.submit();
                    }
                    foundation_samples(device,parallel_full?"periodic_full_parallel":schedule==0?"periodic_full":
                        schedule==1?"periodic_atomic":"periodic_incidence",n,10,capacity,
                        2*distribution+rebuild,[&] {
                            device.begin(); gpu::copy(device,initial.view(),output.view()); device.submit();
                        },[&] {
                            if (rebuild) prepare_topology();
                            if (!schedule) gpu::periodic_pairs_full(device,full,params,positions.matrix(pl),
                                keys.view(),indices.view(),bins.view(),output.matrix(ol));
                            else if (parallel_full)
                                gpu::periodic_pairs_full<32>(device,parallel,params,positions.matrix(pl),
                                    keys.view(),indices.view(),bins.view(),output.matrix(ol));
                            else if (schedule==1) {
                                gpu::fill32(device,fill,output.matrix(ol),0.f);
                                gpu::periodic_pairs_atomic(device,atomic,params,positions.matrix(pl),
                                    endpoints.view(),total.view(),output.matrix(ol));
                            } else gpu::periodic_pairs_incidence(device,values,gather,params,positions.matrix(pl),
                                endpoints.view(),total.view(),offsets.view(),incidence.view(),
                                pair_values.matrix({capacity,10}),output.matrix(ol));
                        },[&] {
                            device.begin();
                            gpu::copy(device,output.view(),read.view());
                            if (half) gpu::copy(device,total.view(),total_read.view());
                            device.submit();
                            std::vector<float> actual(seed.size()); read.read(actual);
                            if (half) {
                                std::array<std::uint32_t,1> observed{};
                                total_read.read(observed);
                                if (observed[0]!=pair_count_ref)
                                    throw std::runtime_error("periodic benchmark pair count mismatch");
                            }
                            sample sums{}, reference{}, bounds{};
                            for (unsigned i=0;i<n;++i) for (unsigned c=0;c<10;++c) {
                                const double v=actual[i*ol.row_stride+c];
                                const double bound=terms[i]?4e-6*std::max(1.,magnitude[i][c])+
                                    fp32_reduction_bound(terms[i]+12,terms[i],magnitude[i][c]):0.;
                                if (!(std::abs(v-expected[i][c])<=bound))
                                    throw std::runtime_error("periodic benchmark numerical mismatch");
                                sums[c]+=v; reference[c]+=expected[i][c]; bounds[c]+=bound;
                            }
                            for (unsigned c=0;c<10;++c)
                                if (!(std::abs(sums[c]-(c<3?0.:reference[c]))<=bounds[c]+1e-12))
                                    throw std::runtime_error("periodic benchmark conservation mismatch");
                            for (std::size_t i=0;i<actual.size();++i)
                                if ((i>=ol.span_size() || i%ol.row_stride>=ol.cols) && actual[i]!=seed[i])
                                    throw std::runtime_error("periodic benchmark guard mismatch");
                            return 0u;
                        });
                }
            }
        }
    }
}

}

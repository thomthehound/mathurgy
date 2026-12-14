#pragma once
#include <mathurgy/gpu/indexed.hpp>
#include <mathurgy/gpu/storage.hpp>
#include "fp32_reduction_cases.hpp"
#include <array>
#include <numeric>

namespace mathurgy::qualification {

struct indexed_fixture {
    std::vector<std::uint32_t> keys, values, offsets, incidence;

    indexed_fixture(unsigned n, unsigned destinations, unsigned pattern)
        : keys(n),values(n),offsets(destinations+1),incidence(n) {
        for (unsigned i=0;i<n;++i) {
            const auto mixed=(i*0x9e3779b9u)^(i>>7);
            keys[i]=pattern==0 ? 0u : pattern==1 ? mixed%destinations :
                i%8 ? 0u : mixed%destinations;
            values[i]=i==0 ? UINT32_MAX : i==1 ? 0u : (i+1)*0xf1234567u;
        }
        gpu::prepare_indexed(keys,offsets,incidence);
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
    auto gather=device.create_pipeline(gpu::kernel::indexed_gather_uint,shaders);
    auto fp=device.create_pipeline(gpu::kernel::indexed_gather_fp32,shaders);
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
    for (unsigned n : {0u,1u,257u,65537u}) for (unsigned pattern : {0u,1u,2u}) {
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
        const auto start=device.storage_alignment()/sizeof(std::uint32_t);
        constexpr std::uint32_t guard=0xdeadbeefu;
        std::vector<std::uint32_t> initial(start+destinations+3,guard),actual(initial.size());
        auto seed=upload(initial);
        auto out=gpu::allocate<std::uint32_t>(device,initial.size(),memory::device);
        auto read=gpu::allocate<std::uint32_t>(device,initial.size(),memory::readback);
        auto logical=out.view(start,destinations);
        for (auto operation : {op::sum,op::minimum,op::maximum}) {
            for (bool atomic_path : {true,false}) {
                const auto initial_value=atomic_path?0x80000000u:gpu::indexed_identity(operation);
                auto expected=data.expected(operation,initial_value);
                if (atomic_path && operation==op::sum)
                    for (std::size_t i=0;i<data.keys.size();++i) expected[data.keys[i]]+=data.values[i];
                device.begin();
                gpu::copy(device,seed.view(),out.view());
                if (atomic_path) {
                    gpu::fill32(device,fill,logical,initial_value);
                    gpu::indexed_accumulate(device,atomic,operation,keys.view(),values.view(),logical);
                    gpu::indexed_accumulate(device,atomic,operation,keys.view(),values.view(),logical);
                } else {
                    gpu::indexed_reduce(device,gather,fill,operation,values.view(),offsets.view(),incidence.view(),logical);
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
            gpu::indexed_reduce(device,gather,fill,op::sum,values.view(),offsets.view(),incidence.view(),logical);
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
        device.begin();
        gpu::fill32(device,fill,fo.view(),12345.f);
        gpu::indexed_reduce(device,fp,fill,op::sum,fv.view(),offsets.view(),incidence.view(),fo.view());
        gpu::copy(device,fo.view(),fr.view()); device.submit(); fr.read(observed);
        for (unsigned j=0;j<destinations;++j) {
            const double error=std::abs(double(observed[j])-sums[j]);
            if (!std::isfinite(error) || error>fp32_reduction_bound((terms[j]+127)/128+7,terms[j],magnitude[j]))
                throw std::runtime_error("indexed FP32 sum mismatch");
        }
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

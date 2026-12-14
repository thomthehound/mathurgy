#pragma once
#include <mathurgy/gpu/indexed.hpp>
#include <mathurgy/gpu/sliced_csr.hpp>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

namespace mathurgy::qualification {

using lifecycle_clock = std::chrono::steady_clock;
inline double lifecycle_ms(lifecycle_clock::duration duration) {
    return std::chrono::duration<double,std::milli>(duration).count();
}

// Measure actual native allocation, staging and copy of the prepared
// representation. Source generation and byte-for-byte readback are untimed.
template<class Device>
void lifecycle_transfer(Device& device, std::string_view operation, unsigned rows, unsigned cols,
                        unsigned pattern, unsigned variant, unsigned sample, double prepare_ms,
                        std::initializer_list<std::span<const std::byte>> sources,
                        std::size_t scratch_bytes=0) {
    using gpu::memory;
    using Buffer=decltype(device.allocate(std::size_t{},memory::device));
    std::vector<Buffer> resident, staging;
    resident.reserve(sources.size()+(scratch_bytes!=0));
    staging.reserve(sources.size());
    std::size_t bytes=0;
    const auto start=lifecycle_clock::now();
    for (auto source : sources) {
        resident.push_back(device.allocate(source.size(),memory::device));
        bytes+=source.size();
    }
    if (scratch_bytes) resident.push_back(device.allocate(scratch_bytes,memory::device));
    const auto allocated=lifecycle_clock::now();
    for (auto source : sources) staging.push_back(device.allocate(source.size(),memory::upload));
    const auto staged=lifecycle_clock::now();
    unsigned i=0;
    for (auto source : sources) staging[i++].write(source);
    const auto written=lifecycle_clock::now();
    device.begin(true);
    for (i=0;i<staging.size();++i) device.copy(staging[i],resident[i]);
    const auto recorded=lifecycle_clock::now();
    device.submit();
    const auto completed=lifecycle_clock::now();
    const auto gpu_ms=device.elapsed_ms();

    // Validate the bytes actually placed in device storage.
    i=0;
    for (auto source : sources) {
        auto readback=device.allocate(source.size(),memory::readback);
        device.begin(); device.copy(resident[i++],readback); device.submit();
        std::vector<std::byte> actual(source.size());
        readback.read(actual);
        if (!std::equal(actual.begin(),actual.end(),source.begin()))
            throw std::runtime_error("sparse lifecycle placement mismatch");
    }
    if (sample)
        std::cout << operation << ',' << rows << ',' << cols << ',' << pattern << ',' << variant
                  << ',' << sample-1 << ',' << bytes << ',' << scratch_bytes << ',' << prepare_ms
                  << ',' << lifecycle_ms(allocated-start) << ',' << lifecycle_ms(staged-allocated)
                  << ',' << lifecycle_ms(written-staged) << ',' << gpu_ms
                  << ',' << lifecycle_ms(recorded-written) << ',' << lifecycle_ms(completed-recorded) << '\n';
}

template<class Device>
void benchmark_sparse_lifecycle(Device& device) {
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
              << "operation,rows,cols,pattern,variant,sample,bytes,scratch_bytes,prepare_ms,device_alloc_ms,upload_alloc_ms,staging_write_ms,copy_gpu_ms,copy_record_ms,copy_submit_wait_ms\n";
    for (unsigned n : {1024u,65536u,1048576u}) for (unsigned destinations : {64u,4096u})
        for (unsigned pattern : {0u,1u,2u}) {
            std::vector<std::uint32_t> keys(n);
            for (unsigned i=0;i<n;++i) {
                const auto mixed=(i*0x9e3779b9u)^(i>>7);
                keys[i]=pattern==0 ? 0u : pattern==1 ? mixed%destinations :
                    i%8 ? 0u : mixed%destinations;
            }
            for (unsigned sample=0;sample<4;++sample) {
                lifecycle_transfer(device,"indexed_topology",n,destinations,pattern,0,sample,0,
                                   {std::as_bytes(std::span(keys))});
                for (unsigned variant : {1u,3u}) {
                    const auto start=lifecycle_clock::now();
                    std::vector<std::uint32_t> offsets(destinations+1),incidence(n);
                    gpu::prepare_indexed(keys,offsets,incidence);
                    std::vector<std::uint32_t> tiles,destination_tiles;
                    if (variant==3) {
                        tiles.resize(gpu::indexed_tile_count(offsets)+1);
                        destination_tiles.resize(offsets.size());
                        gpu::prepare_indexed_tiles(offsets,tiles,destination_tiles);
                    }
                    const auto preparation=lifecycle_ms(lifecycle_clock::now()-start);
                    if (variant==1)
                        lifecycle_transfer(device,"indexed_topology",n,destinations,pattern,variant,sample,preparation,
                            {std::as_bytes(std::span(offsets)),std::as_bytes(std::span(incidence))});
                    else
                        lifecycle_transfer(device,"indexed_topology",n,destinations,pattern,variant,sample,preparation,
                            {std::as_bytes(std::span(tiles)),std::as_bytes(std::span(destination_tiles)),
                             std::as_bytes(std::span(incidence))},(tiles.size()-1)*sizeof(std::uint32_t));
                }
            }
        }

    for (unsigned n : {1024u,32768u,65535u}) for (unsigned pattern : {0u,1u,2u,3u}) {
        std::vector<std::uint32_t> offsets(n+1),indices;
        std::vector<float> values;
        for (unsigned row=0;row<n;++row) {
            const unsigned width=pattern==0 ? 3u : pattern==1 ? 17u :
                pattern==2 ? row%9 : row%127==0 ? 129u : row%9;
            for (unsigned j=0;j<width;++j) {
                indices.push_back((row*17u+j*31u)%n);
                values.push_back(float(int((row+j)%7)-3));
            }
            offsets[row+1]=static_cast<unsigned>(indices.size());
        }
        for (unsigned sample=0;sample<4;++sample) {
            auto start=lifecycle_clock::now();
            gpu::validate_csr(n,n,offsets,indices);
            auto preparation=lifecycle_ms(lifecycle_clock::now()-start);
            lifecycle_transfer(device,"csr_topology",n,n,pattern,0,sample,preparation,
                {std::as_bytes(std::span(offsets)),std::as_bytes(std::span(indices))});
            lifecycle_transfer(device,"csr_coefficients",n,n,pattern,0,sample,0,
                {std::as_bytes(std::span(values))});

            start=lifecycle_clock::now();
            const gpu::sliced_csr_topology topology(n,n,offsets,indices);
            preparation=lifecycle_ms(lifecycle_clock::now()-start);
            lifecycle_transfer(device,"csr_topology",n,n,pattern,1,sample,preparation,
                {std::as_bytes(topology.layout()),std::as_bytes(topology.columns())});
            start=lifecycle_clock::now();
            std::vector<float> packed(topology.packed_slots());
            topology.pack_values(values,packed);
            preparation=lifecycle_ms(lifecycle_clock::now()-start);
            lifecycle_transfer(device,"csr_coefficients",n,n,pattern,1,sample,preparation,
                {std::as_bytes(std::span(packed))});
        }
    }
}

}

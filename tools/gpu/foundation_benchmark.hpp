#pragma once
#include <mathurgy/gpu/storage.hpp>
#include <mathurgy/gpu/gemm.hpp>
#include <mathurgy/gpu/csr.hpp>
#include <mathurgy/gpu/reduction.hpp>
#include <mathurgy/gpu/sort.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

namespace mathurgy::qualification {

template<class Device, class Prepare, class Record, class Verify>
void foundation_samples(Device& device, std::string_view operation,
                        unsigned rows, unsigned cols, unsigned inner, unsigned variant,
                        Prepare prepare, Record record, Verify verify) {
    using clock = std::chrono::steady_clock;
    const auto ms = [](auto duration) { return std::chrono::duration<double,std::milli>(duration).count(); };
    for (unsigned sample=0; sample<4; ++sample) {
        prepare();
        const auto start=clock::now();
        device.begin(true);
        record();
        const auto recorded=clock::now();
        device.submit();
        const auto completed=clock::now();
        const double gpu_ms=device.elapsed_ms(), record_ms=ms(recorded-start),
                     submit_ms=ms(completed-recorded), wall_ms=ms(completed-start);
        if (!(gpu_ms>0 && record_ms>=0 && submit_ms>0 && wall_ms>0) ||
            !std::isfinite(gpu_ms) || !std::isfinite(wall_ms))
            throw std::runtime_error("invalid foundation benchmark timestamp");
        verify();
        if (sample)
            std::cout << operation << ',' << rows << ',' << cols << ',' << inner << ',' << variant
                      << ',' << sample-1 << ',' << gpu_ms << ',' << record_ms << ','
                      << submit_ms << ',' << wall_ms << '\n';
    }
}

template<class Device, class T>
auto foundation_upload(Device& device, const std::vector<T>& values) {
    auto upload=gpu::allocate<T>(device,values.size(),gpu::memory::upload);
    auto resident=gpu::allocate<T>(device,values.size(),gpu::memory::device);
    upload.write(values);
    device.begin();
    gpu::copy(device,upload.view(),resident.view());
    device.submit();
    return resident;
}

template<class Device, class Pipeline, class Output, class T, class Record>
void foundation_exact(Device& device, Pipeline& fill, std::string_view operation,
                      unsigned rows, unsigned cols, unsigned inner, unsigned variant,
                      Output& output, const std::vector<T>& expected, Record record) {
    auto readback=gpu::allocate<T>(device,expected.size(),gpu::memory::readback);
    std::vector<T> actual(expected.size());
    foundation_samples(device,operation,rows,cols,inner,variant,[&] {
        device.begin();
        gpu::fill32(device,fill,output.view(),(std::numeric_limits<T>::max)());
        device.submit();
    },record,[&] {
        device.begin();
        gpu::copy(device,output.view(),readback.view());
        device.submit();
        readback.read(actual);
        if (actual!=expected) throw std::runtime_error("foundation numerical mismatch: "+std::string(operation));
    });
}

template<class Device>
void benchmark_foundation(Device& device, const std::filesystem::path& shaders) {
    using gpu::memory;
    auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
    auto combine=device.create_pipeline(gpu::kernel::vector_combine_fp32,shaders);
    auto dot=device.create_pipeline(gpu::kernel::dot_fp32,shaders);
    auto reduce=device.create_pipeline(gpu::kernel::reduce_fp32,shaders);
    auto scan=device.create_pipeline(gpu::kernel::scan_uint,shaders);
    auto add=device.create_pipeline(gpu::kernel::scan_add_uint,shaders);
    auto rank=device.create_pipeline(gpu::kernel::radix_rank_uint,shaders);
    auto scatter=device.create_pipeline(gpu::kernel::radix_scatter_uint,shaders);
    auto gemm=gpu::make_gemm_pipelines(device,shaders,fill);
    auto gemv=device.create_pipeline(gpu::kernel::gemv_fp32,shaders);
    auto spmv=device.create_pipeline(gpu::kernel::csr_spmv,shaders);
    auto spmm=device.create_pipeline(gpu::kernel::csr_spmm,shaders);
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
              << "operation,rows,cols,inner,variant,sample,gpu_ms,record_ms,submit_wait_ms,wall_ms\n";

    for (unsigned n : {1024u,65536u,1048576u,8388608u}) {
        std::vector<float> a(n),b(n),expected(n);
        std::int64_t dot_reference=0;
        for (unsigned i=0;i<n;++i) {
            a[i]=float(int(i%3)-1);
            b[i]=float(int((i/7+i)%3)-1);
            expected[i]=2*a[i]-b[i];
            dot_reference+=static_cast<int>(a[i]*b[i]);
        }
        // Every partial sum is an integer of magnitude at most n.
        auto da=foundation_upload(device,a), db=foundation_upload(device,b);
        auto out=gpu::allocate<float>(device,n,memory::device);
        foundation_exact(device,fill,"axpby",n,1,0,0,out,expected,[&] {
            gpu::axpby(device,combine,2.f,da.view(),-1.f,db.view(),out.view());
        });
        auto total=gpu::allocate<float>(device,1,memory::device);
        gpu::sum32 workspace(device,n);
        foundation_exact(device,fill,"dot",n,1,0,0,total,std::vector<float>{float(dot_reference)},[&] {
            workspace.record_dot(dot,reduce,fill,da.view(),db.view(),total.view());
        });
    }

    for (unsigned n : {1024u,65536u,1048576u}) {
        std::vector<std::uint32_t> values(n),expected(n),actual(n);
        std::uint32_t sum=0;
        for (unsigned i=0;i<n;++i) {
            values[i]=0xf1234567u*(i+1u)^(i>>3);
            expected[i]=sum; sum+=values[i];
        }
        auto input=foundation_upload(device,values);
        auto output=gpu::allocate<std::uint32_t>(device,n,memory::device);
        auto total=gpu::allocate<std::uint32_t>(device,1,memory::device);
        auto readback=gpu::allocate<std::uint32_t>(device,n,memory::readback);
        auto rt=gpu::allocate<std::uint32_t>(device,1,memory::readback);
        gpu::exclusive_scan workspace(device,n);
        foundation_samples(device,"scan",n,1,0,0,[&] {
            device.begin();
            gpu::fill32(device,fill,output.view(),0xdeadbeefu);
            gpu::fill32(device,fill,total.view(),~sum);
            device.submit();
        },[&] {
            workspace.record(scan,add,input.native(),output.native(),total.native());
        },[&] {
            device.begin();
            gpu::copy(device,output.view(),readback.view());
            gpu::copy(device,total.view(),rt.view());
            device.submit();
            readback.read(actual);
            std::array<std::uint32_t,1> observed{}; rt.read(observed);
            if (actual!=expected || observed[0]!=sum) throw std::runtime_error("foundation scan mismatch");
        });

        gpu::radix_sort_uint sorting(device,n);
        auto hk=gpu::allocate<std::uint32_t>(device,n,memory::upload);
        auto hp=gpu::allocate<std::uint32_t>(device,n,memory::upload);
        auto keys=gpu::allocate<std::uint32_t>(device,n,memory::device);
        auto payload=gpu::allocate<std::uint32_t>(device,n,memory::device);
        auto rp=gpu::allocate<std::uint32_t>(device,n,memory::readback);
        std::vector<std::uint32_t> order(n), indices(n), observed(n);
        std::iota(indices.begin(),indices.end(),0u); hp.write(indices);
        for (unsigned bits : {8u,16u,32u}) {
            const auto maximum=UINT32_MAX>>(32-bits);
            for (unsigned i=0;i<n;++i) values[i]=(0x9e3779b9u*(i+1u)^(i>>7))&maximum;
            hk.write(values);
            order=indices;
            std::stable_sort(order.begin(),order.end(),[&](auto a,auto b){return values[a]<values[b];});
            foundation_samples(device,"radix",n,1,0,bits,[&] {
                device.begin();
                gpu::copy(device,hk.view(),keys.view());
                gpu::copy(device,hp.view(),payload.view());
                device.submit();
            },[&] {
                sorting.record(rank,scan,add,scatter,keys.native(),payload.native(),maximum);
            },[&] {
                device.begin();
                gpu::copy(device,keys.view(),readback.view());
                gpu::copy(device,payload.view(),rp.view());
                device.submit();
                readback.read(actual); rp.read(observed);
                if (observed!=order) throw std::runtime_error("foundation radix stability mismatch");
                for (unsigned i=0;i<n;++i)
                    if (actual[i]!=values[order[i]]) throw std::runtime_error("foundation radix key mismatch");
            });
        }
    }

    for (auto d : {gpu::dimensions{32,32,32},gpu::dimensions{128,128,128},
                   gpu::dimensions{512,512,512},gpu::dimensions{1024,1024,1024},
                   gpu::dimensions{64,1024,128}}) {
        const auto m=d.rows,n=d.cols,k=d.inner;
        std::vector<float> a(std::size_t(m)*k),b(std::size_t(k)*n),expected(std::size_t(m)*n);
        int contraction=0;
        for (unsigned i=0;i<k;++i) contraction+=(int(i%5)-2)*(int(i%3)+1);
        for (unsigned r=0;r<m;++r) for (unsigned i=0;i<k;++i)
            a[r*k+i]=float((int(r%7)-3)*(int(i%5)-2));
        for (unsigned i=0;i<k;++i) for (unsigned c=0;c<n;++c)
            b[i*n+c]=float((int(c%9)-4)*(int(i%3)+1));
        for (unsigned r=0;r<m;++r) for (unsigned c=0;c<n;++c)
            expected[r*n+c]=float((int(r%7)-3)*(int(c%9)-4)*contraction);
        auto da=foundation_upload(device,a),db=foundation_upload(device,b);
        auto dc=gpu::allocate<float>(device,expected.size(),memory::device);
        foundation_exact(device,fill,"gemm",m,n,k,0,dc,expected,[&] {
            gpu::gemm(device,gemm,da.matrix({m,k}),db.matrix({k,n}),dc.matrix({m,n}));
        });
    }

    for (auto d : {gpu::dimensions{32,128,0},gpu::dimensions{256,4096,0},
                   gpu::dimensions{4096,256,0},gpu::dimensions{2048,2048,0}}) {
        const auto m=d.rows,n=d.cols;
        std::vector<float> a(std::size_t(m)*n),x(n),z(m),y(m),yt(n);
        for (unsigned r=0;r<m;++r) {
            z[r]=float(int(r%7)-3);
            for (unsigned c=0;c<n;++c) a[r*n+c]=float(int((r*7+c*13)%17)-8);
        }
        for (unsigned c=0;c<n;++c) x[c]=float(int(c%5)-2);
        for (unsigned r=0;r<m;++r) for (unsigned c=0;c<n;++c) {
            y[r]+=a[r*n+c]*x[c]; yt[c]+=a[r*n+c]*z[r];
        }
        auto da=foundation_upload(device,a),dx=foundation_upload(device,x),dz=foundation_upload(device,z);
        auto dy=gpu::allocate<float>(device,m,memory::device),dt=gpu::allocate<float>(device,n,memory::device);
        foundation_exact(device,fill,"gemv",m,n,0,0,dy,y,[&] {
            gpu::gemv(device,gemv,fill,da.matrix({m,n}),dx.view(),dy.view());
        });
        foundation_exact(device,fill,"gemv",m,n,0,1,dt,yt,[&] {
            gpu::gemv(device,gemv,fill,da.matrix({m,n}),dz.view(),dt.view(),gpu::matrix_op::transpose);
        });
    }

    for (unsigned n : {1024u,32768u,65535u}) for (unsigned width : {3u,17u,129u}) {
        std::vector<std::uint32_t> offsets(n+1),indices(std::size_t(n)*width);
        std::vector<float> values(indices.size()),x(n),expected(n);
        for (unsigned i=0;i<n;++i) x[i]=float(int(i%13)-6);
        for (unsigned r=0;r<n;++r) {
            offsets[r]=r*width;
            for (unsigned j=0;j<width;++j) {
                const auto i=r*width+j;
                indices[i]=(r*17u+j*31u)%n;
                values[i]=float(int((r+j)%7)-3);
                expected[r]+=values[i]*x[indices[i]];
            }
        }
        offsets[n]=n*width;
        gpu::validate_csr(n,n,offsets,indices);
        auto o=foundation_upload(device,offsets),i=foundation_upload(device,indices);
        auto v=foundation_upload(device,values),dx=foundation_upload(device,x);
        auto dy=gpu::allocate<float>(device,n,memory::device);
        const gpu::csr_view matrix(n,o.view(),i.view(),v.view());
        for (auto schedule : {gpu::csr_row_lanes::scalar,gpu::csr_row_lanes::eight,
                              gpu::csr_row_lanes::thirty_two,gpu::csr_row_lanes::workgroup})
            foundation_exact(device,fill,"spmv",n,n,width,static_cast<unsigned>(schedule),dy,expected,[&] {
                gpu::spmv(device,spmv,fill,matrix,dx.view(),dy.view(),nullptr,schedule);
            });

        if (n==1024 && width<=17) for (unsigned cols : {16u,129u,257u}) {
            std::vector<float> b(std::size_t(n)*cols),c(b.size());
            for (unsigned r=0;r<n;++r) for (unsigned j=0;j<cols;++j) {
                const float scale=float(int(j%7)-3);
                b[r*cols+j]=x[r]*scale;
                c[r*cols+j]=expected[r]*scale;
            }
            auto db=foundation_upload(device,b);
            auto dc=gpu::allocate<float>(device,c.size(),memory::device);
            foundation_exact(device,fill,"spmm",n,cols,width,0,dc,c,[&] {
                gpu::spmm(device,spmm,fill,matrix,db.matrix({n,cols}),dc.matrix({n,cols}));
            });
        }
    }
}
}

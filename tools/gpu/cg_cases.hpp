#pragma once
#include "gemm_cases.hpp"
#include "cg_batch_fixture.hpp"
#include <mathurgy/gpu/conjugate_gradient.hpp>
#include <limits>
#include <mathurgy/gpu/matrix_ops.hpp>
#include <mathurgy/gpu/storage.hpp>

namespace mathurgy::qualification {

template<class Device, class Pipeline>
void qualify_cg(Device& device, gpu::cg_pipelines<Pipeline>& kernels, Pipeline& spmv, Pipeline& gemv, Pipeline& scalar_cg) {
    using gpu::memory;
    // Qualify the control shader's dispatch packets across terminal transitions.
    {
        auto scalar = device.allocate(256*sizeof(float), memory::device);
        auto state = device.allocate(sizeof(iteration_state), memory::device);
        auto rows = device.allocate(sizeof(gpu::groups), memory::device, gpu::buffer_usage::indirect);
        auto tiles = device.allocate(sizeof(gpu::groups), memory::device, gpu::buffer_usage::indirect);
        struct phase_case { unsigned phase; float value; bool running; float coefficient; };
        constexpr phase_case cases[]{
            {0, 4.f, true, 0.f}, {1, 0.f, false, 0.f}, {1, 2.f, false, 0.f},
            {0, 4.f, true, 0.f}, {1, 2.f, true, 2.f}, {2, 0.f, false, 2.f},
            {0, 0.f, false, 0.f},
            {0, 54768672.f, true, 0.f}, {1, 54768672.f, true, 1.f},
            {2, 54768672.f, true, 1.f},
            {0, 1.f, true, 0.f}, {1, 3.f, true, 1.f/3.f}, {2, 3.f, true, 3.f},
            {0, 7.f, true, 0.f}, {1, 11.f, true, 7.f/11.f}, {2, 11.f, true, 11.f/7.f},
            {0, 0x1.fffffep-126f, true, 0.f}, {1, 0x1.fffffep+0f, true, 0x1p-126f},
            {0, 0x1.fffffep-126f, true, 0.f}, {1, 2.f, true, 0x1p-126f},
            {0, 0x1p-126f, true, 0.f}, {1, 2.f, false, 0.f},
            {0, 0x1.fffffep+127f, true, 0.f}, {1, 0.5f, false, 0.f}};
        for (unsigned count : {1u,2u,8u,9u,32u,33u,128u,129u,256u}) {
            std::vector<decltype(scalar)> uploads, snapshots, states;
            for (const auto& c : cases) {
                auto upload = device.allocate(scalar.size(), memory::upload);
                std::array<float,256> partials{};
                if (count > 1 && c.value >= 2*std::numeric_limits<float>::min()) {
                    partials[0] = c.value*0.5f;
                    partials[count-1] = c.value*0.5f;
                } else partials[count-1] = c.value;
                upload.write(std::as_bytes(std::span(partials)));
                uploads.push_back(std::move(upload));
                states.push_back(device.allocate(sizeof(iteration_state), memory::readback));
                for (unsigned i = 0; i < 2; ++i)
                    snapshots.push_back(device.allocate(sizeof(gpu::groups), memory::readback));
            }
            device.begin();
            decltype(scalar)* reads[]{&scalar};
            decltype(scalar)* writes[]{&state, &rows, &tiles};
            for (unsigned i = 0; i < std::size(cases); ++i) {
                device.copy(uploads[i], scalar);
                device.dispatch(kernels.control, {1}, reads, writes, {cases[i].phase, 0, 65535, count});
                device.copy(rows, snapshots[2*i]);
                device.copy(tiles, snapshots[2*i+1]);
                device.copy(state, states[i]);
            }
            device.submit();
            for (unsigned i = 0; i < std::size(cases); ++i) {
                iteration_state observed{};
                states[i].read(std::as_writable_bytes(std::span(&observed, 1)));
                if (observed.coefficient != cases[i].coefficient)
                    throw std::runtime_error("CG scalar coefficient mismatch");
                const std::array<std::uint32_t, 2> full{65535, count};
                for (unsigned j = 0; j < full.size(); ++j) {
                    std::array<std::uint32_t, 3> packet{};
                    snapshots[2*i+j].read(std::as_writable_bytes(std::span(packet)));
                    if (packet != std::array<std::uint32_t, 3>{cases[i].running ? full[j] : 0, 1, 1})
                        throw std::runtime_error("CG dispatch packet mismatch");
                }
            }
        }
        std::cout << "CG scalar coefficients and dispatch packets: nine reduction extents, exact ratios, breakdown, full/zero grids and reinitialization passed\n";
    }
    struct fixture { unsigned n; float diagonal; bool exact_initial, limited; };
    for (const auto test : {fixture{1,4,false,false}, fixture{17,4,false,false},
             fixture{257,4,false,false}, fixture{1025,4,false,false},
             fixture{17,4,true,false}, fixture{1,-1,false,false},
             fixture{1,0,false,false}, fixture{17,4,false,true}}) {
        const auto n = test.n;
        std::vector<std::uint32_t> offsets{0}, columns;
        std::vector<float> coefficients, expected(n), rhs(n), initial(n), actual(n);
        for (unsigned i = 0; i < n; ++i) {
            if (i) { columns.push_back(i - 1); coefficients.push_back(-1); }
            columns.push_back(i); coefficients.push_back(test.diagonal);
            if (i + 1 < n) { columns.push_back(i + 1); coefficients.push_back(-1); }
            offsets.push_back(static_cast<unsigned>(columns.size()));
            expected[i] = float(int(i % 17) - 8) / 8.f;
            initial[i] = test.exact_initial ? expected[i] : float(int(i % 5) - 2) / 16.f;
        }
        for (unsigned row = 0; row < n; ++row)
            for (auto j = offsets[row]; j < offsets[row + 1]; ++j)
                rhs[row] += coefficients[j] * expected[columns[j]];
        if (test.diagonal == 0) rhs[0] = 1; // Inconsistent singular system.
        gpu::validate_csr(n, n, offsets, columns);
        const auto stage = [&](const auto& data) {
            const auto bytes = std::as_bytes(std::span(data));
            auto storage = device.allocate(bytes.size(), memory::upload);
            storage.write(bytes);
            return storage;
        };
        auto ho = stage(offsets), hc = stage(columns), ha = stage(coefficients),
             hb = stage(rhs), hx = stage(initial);
        auto o = device.allocate(ho.size(), memory::device);
        auto c = device.allocate(hc.size(), memory::device);
        auto a = device.allocate(ha.size(), memory::device);
        auto b = device.allocate(hb.size(), memory::device);
        auto x = device.allocate(hx.size(), memory::device);
        auto rx = device.allocate(x.size(), memory::readback);
        auto rs = device.allocate(sizeof(iteration_state), memory::readback);
        auto norm = device.allocate(4, memory::device);
        auto rn = device.allocate(4, memory::readback);
        constexpr float tolerance_squared = 1e-10f;
        const gpu::csr_view matrix(n, gpu::view<std::uint32_t>(o, 0, offsets.size()),
            gpu::view<std::uint32_t>(c, 0, columns.size()), gpu::view<float>(a, 0, coefficients.size()));
        const row_major_layout layout{n,n,n+3};
        std::vector<float> dense(layout.span_size(), -12345.f);
        for (unsigned row=0; row<n; ++row) {
            std::fill_n(dense.begin()+row*layout.row_stride,n,0.f);
            for (auto j=offsets[row]; j<offsets[row+1]; ++j)
                dense[row*layout.row_stride+columns[j]]=coefficients[j];
        }
        auto hd=stage(dense), dd=device.allocate(hd.size(),memory::device);
        device.begin();
        device.copy(ho,o); device.copy(hc,c); device.copy(ha,a); device.copy(hd,dd);
        device.copy(hb,b);
        device.submit();
        const auto rhs_view = gpu::view<float>(b, 0, n);
        const auto norm_view = gpu::view<float>(norm, 0, 1);
        const auto exercise = [&](auto input, Pipeline& matvec, const char* name, gpu::csr_row_lanes schedule) {
            gpu::conjugate_gradient solver(device, kernels, matvec, input, tolerance_squared, gpu::view<float>(x, 0, n), schedule);
            device.begin();
            device.copy(hx, x);
            solver.record_init(rhs_view);
            device.submit();

            // Record bounded batches without reading convergence or coefficients.
            const unsigned budget = test.limited ? 1 : 24;
            for (unsigned first = 0; first < budget; first += 3) {
                device.begin();
                for (unsigned j = first; j < std::min(first + 3, budget); ++j)
                    solver.record_step();
                if (first == 0 && budget > 3)
                    solver.record_residual_sq(rhs_view, norm_view);
                device.submit();
            }
            float recomputed_squared = 0;
            const auto observe = [&] {
                device.begin();
                solver.record_residual_sq(rhs_view, norm_view);
                device.copy(norm, rn);
                device.copy(x, rx); device.copy(solver.status_view().bytes(), gpu::buffer_range(rs));
                device.submit();
                rx.read(std::as_writable_bytes(std::span(actual)));
                rn.read(std::as_writable_bytes(std::span(&recomputed_squared, 1)));
                std::array<iteration_state, 1> data{};
                rs.read(std::as_writable_bytes(std::span(data)));
                return data[0];
            };
            const auto result = observe();
            double true_squared = 0, max_error = 0, residual_error_squared = 0;
            constexpr double epsilon = std::numeric_limits<float>::epsilon();
            for (unsigned row = 0; row < n; ++row) {
                double ax = 0, magnitude = std::abs(double(rhs[row]));
                for (auto j = offsets[row]; j < offsets[row + 1]; ++j) {
                    const double term = double(coefficients[j]) * actual[columns[j]];
                    ax += term;
                    magnitude += std::abs(term);
                }
                const double row_error = 8 * epsilon * magnitude;
                residual_error_squared += row_error * row_error;
                const double residual = double(rhs[row]) - ax;
                true_squared += residual * residual;
                if (!std::isfinite(actual[row])) throw std::runtime_error("nonfinite CG solution");
                max_error = std::max(max_error, std::abs(double(actual[row]) - expected[row]));
            }
            // Account for FP32 row products, cancellation and the norm reduction.
            const double norm_error = std::sqrt(residual_error_squared) +
                                      16 * epsilon * std::sqrt(true_squared);
            if (!std::isfinite(recomputed_squared) || recomputed_squared < 0 ||
                std::abs(std::sqrt(double(recomputed_squared)) - std::sqrt(true_squared)) > norm_error ||
                (test.exact_initial && recomputed_squared != 0))
                throw std::runtime_error("CG recomputed residual mismatch");
            if (test.diagonal <= 0) {
                if (result.status != iteration_status::breakdown || result.iterations != 0 || actual != initial)
                    throw std::runtime_error("CG curvature breakdown not preserved");
            } else if (test.limited) {
                if (result.status != iteration_status::running || result.iterations != 1 ||
                    !(max_error > 1e-5))
                    throw std::runtime_error("CG iteration budget not preserved");
            } else {
                if (result.status != iteration_status::residual_converged ||
                    !(result.residual_squared >= 0 && result.residual_squared <= tolerance_squared) ||
                    !(true_squared <= 4e-10) || max_error > 1e-5 ||
                    (test.exact_initial ? result.iterations != 0 || actual != initial :
                     result.iterations == 0 || result.iterations > budget))
                    throw std::runtime_error("CG convergence or true residual mismatch");
            }
            if (!test.limited) {
                const auto saved = actual;
                const float saved_norm = recomputed_squared;
                device.begin();
                solver.record_step();
                device.submit();
                const auto after = observe();
                if (actual != saved || after.status != result.status || after.iterations != result.iterations ||
                    after.residual_squared != result.residual_squared || recomputed_squared != saved_norm)
                    throw std::runtime_error("terminal CG state changed");
            }
            std::cout << "Resident " << name << ": " << n << " rows, status " << static_cast<unsigned>(result.status)
                      << ", iterations " << result.iterations << ", recursive residual squared "
                      << result.residual_squared << ", true residual squared " << true_squared
                      << ", recomputed FP32 residual squared " << recomputed_squared
                      << ", maximum solution error " << max_error << '\n';
        };
        exercise(matrix, spmv, "CSR CG", gpu::csr_row_lanes::workgroup);
        exercise(matrix, scalar_cg, "scalar-row CSR CG", gpu::csr_row_lanes::scalar);
        exercise(gpu::matrix<float>(dd,layout),gemv,"dense CG", gpu::csr_row_lanes::workgroup);
    }
}

template<class Device, class Pipeline>
void qualify_pcg(Device& device, const std::filesystem::path& shaders, gpu::cg_pipelines<Pipeline>& kernels,
                 Pipeline& spmv, Pipeline& gemv, Pipeline& scalar_cg) {
    using gpu::memory;
    auto init=device.create_pipeline(gpu::kernel::pcg_init,shaders);
    auto control=device.create_pipeline(gpu::kernel::pcg_control,shaders);
    auto update=device.create_pipeline(gpu::kernel::pcg_update,shaders);
    auto reciprocal=device.create_pipeline(gpu::kernel::vector_reciprocal_fp32,shaders);
    auto dense_diag=device.create_pipeline(gpu::kernel::matrix_diagonal_fp32,shaders);
    auto sparse_diag=device.create_pipeline(gpu::kernel::csr_diagonal_fp32,shaders);
    const auto upload=[&](const auto& values) {
        using T=typename std::decay_t<decltype(values)>::value_type;
        auto h=gpu::allocate<T>(device,values.size(),memory::upload); h.write(values); return h;
    };
    constexpr unsigned n=257;
    const row_major_layout layout{n,n,n+3};
    for (bool coupled : {false,true}) {
        std::vector<float> a(layout.span_size(),-12345.f), expected(n), rhs(n), initial(n);
        std::vector<std::uint32_t> offsets(n+1), columns;
        std::vector<float> values;
        for (unsigned i=0;i<n;++i) expected[i]=float(int(i%9)-4)/4.f;
        const auto d=[&](unsigned i) { return float(1u << (i%(coupled?5:11))); };
        for (unsigned row=0;row<n;++row) {
            std::fill_n(a.begin()+row*layout.row_stride,n,0.f);
            const auto add=[&](unsigned col,float value) {
                columns.push_back(col); values.push_back(value);
                a[row*layout.row_stride+col]=value; rhs[row]+=value*expected[col];
            };
            if (coupled && row) add(row-1,-d(row)*d(row-1));
            add(row,4*d(row)*d(row));
            if (coupled && row+1<n) add(row+1,-d(row)*d(row+1));
            offsets[row+1]=static_cast<std::uint32_t>(columns.size());
        }
        auto ha=upload(a), hb=upload(rhs), hx=upload(initial), hv=upload(values);
        auto ho=upload(offsets), hi=upload(columns);
        auto da=gpu::allocate<float>(device,a.size(),memory::device),
             db=gpu::allocate<float>(device,n,memory::device),
             dx=gpu::allocate<float>(device,n,memory::device),
             dv=gpu::allocate<float>(device,values.size(),memory::device),
             diag=gpu::allocate<float>(device,n,memory::device),
             inverse=gpu::allocate<float>(device,n,memory::device),
             norm=gpu::allocate<float>(device,1,memory::device);
        auto doff=gpu::allocate<std::uint32_t>(device,offsets.size(),memory::device),
             di=gpu::allocate<std::uint32_t>(device,columns.size(),memory::device);
        auto rx=gpu::allocate<float>(device,n,memory::readback),
             rn=gpu::allocate<float>(device,1,memory::readback),
             ri=gpu::allocate<float>(device,n,memory::readback);
        auto rs=gpu::allocate<iteration_state>(device,1,memory::readback);
        const gpu::csr_view csr(n,doff.view(),di.view(),dv.view());
        const auto dense=da.matrix(layout);
        device.begin();
        gpu::copy(device,ha.view(),da.view()); gpu::copy(device,hb.view(),db.view());
        gpu::copy(device,hv.view(),dv.view()); gpu::copy(device,ho.view(),doff.view());
        gpu::copy(device,hi.view(),di.view()); device.submit();
        const auto exercise=[&](auto matrix, Pipeline& matvec, const char* name, gpu::csr_row_lanes schedule) {
            const gpu::diagonal_preconditioner preconditioner{inverse.view(),init,control,update};
            constexpr float tolerance=1e-8f;
            gpu::conjugate_gradient solver(device,kernels,matvec,matrix,tolerance,dx.view(),schedule,preconditioner);
            device.begin();
            gpu::copy(device,hx.view(),dx.view());
            if constexpr (std::is_same_v<decltype(matrix),std::remove_cv_t<decltype(csr)>>)
                gpu::diagonal(device,sparse_diag,kernels.fill,matrix,diag.view());
            else gpu::diagonal(device,dense_diag,matrix,diag.view());
            gpu::reciprocal(device,reciprocal,diag.view(),inverse.view());
            gpu::copy(device,inverse.view(),ri.view());
            solver.record_init(db.view()); device.submit();
            std::vector<float> observed_inverse(n);
            ri.read(observed_inverse);
            for (unsigned i=0;i<n;++i) {
                const float expected_inverse=1.f/(4*d(i)*d(i));
                if (observed_inverse[i]!=expected_inverse) {
                    std::cerr << name << ": diagonal reciprocal mismatch at row " << i
                              << ", actual " << std::hexfloat << observed_inverse[i]
                              << ", expected " << expected_inverse << std::defaultfloat << '\n';
                    throw std::runtime_error("Jacobi inverse diagonal mismatch");
                }
            }
            for (unsigned batch=0;batch<(coupled?16u:1u);++batch) {
                device.begin();
                for (unsigned i=0;i<(coupled?4u:1u);++i) solver.record_step();
                if (coupled && batch==0) solver.record_residual_sq(db.view(),norm.view());
                device.submit();
            }
            const auto observe=[&] {
                device.begin();
                solver.record_residual_sq(db.view(),norm.view());
                gpu::copy(device,dx.view(),rx.view()); gpu::copy(device,norm.view(),rn.view());
                gpu::copy(device,solver.status_view(),rs.view()); device.submit();
                std::array<iteration_state,1> state{}; rs.read(state); return state[0];
            };
            const auto status=observe();
            std::vector<float> actual(n); rx.read(actual);
            std::array<float,1> residual{}; rn.read(residual);
            double true_squared=0,b_squared=0,max_error=0,rounding_squared=0;
            constexpr double eps=std::numeric_limits<float>::epsilon();
            for (unsigned row=0;row<n;++row) {
                double ax=0,magnitude=std::abs(double(rhs[row]));
                for (auto j=offsets[row];j<offsets[row+1];++j) {
                    const double term=double(values[j])*actual[columns[j]];
                    ax+=term; magnitude+=std::abs(term);
                }
                const double r=double(rhs[row])-ax, bound=8*eps*magnitude;
                true_squared+=r*r; b_squared+=double(rhs[row])*rhs[row]; rounding_squared+=bound*bound;
                max_error=std::max(max_error,std::abs(double(actual[row])-expected[row]));
                if (!std::isfinite(actual[row])) throw std::runtime_error("nonfinite PCG solution");
            }
            if (status.status!=iteration_status::residual_converged || status.residual_squared>tolerance ||
                !std::isfinite(status.residual_squared) || status.residual_squared<0 ||
                !std::isfinite(residual[0]) || residual[0]<0 ||
                std::abs(std::sqrt(double(residual[0]))-std::sqrt(true_squared))>
                    std::sqrt(rounding_squared)+16*eps*std::sqrt(true_squared) ||
                (coupled ? (status.iterations<2 || status.iterations>64 || max_error>2e-4 ||
                            true_squared>4e-12*b_squared) :
                           (status.iterations!=1 || actual!=expected || residual[0]!=0)))
            {
                std::cerr << name << ": " << (coupled?"coupled":"diagonal")
                          << ", status " << static_cast<unsigned>(status.status)
                          << ", iterations " << status.iterations
                          << ", coefficient " << std::hexfloat << status.coefficient << std::defaultfloat
                          << ", recursive residual squared " << status.residual_squared
                          << ", recomputed FP32 residual squared " << residual[0]
                          << ", true residual squared " << true_squared
                          << ", maximum solution error " << max_error << '\n';
                throw std::runtime_error("Jacobi PCG convergence or residual mismatch");
            }
            device.begin(); solver.record_step(); device.submit();
            const auto after=observe();
            std::vector<float> repeated(n); rx.read(repeated);
            if (repeated!=actual || after.status!=status.status || after.iterations!=status.iterations ||
                after.residual_squared!=status.residual_squared)
                throw std::runtime_error("terminal PCG state changed");
            std::cout << "Jacobi " << name << ": " << (coupled?"coupled":"diagonal") << ", iterations "
                      << status.iterations << ", true residual squared " << true_squared
                      << ", maximum solution error " << max_error << '\n';
        };
        exercise(csr,spmv,"CSR PCG",gpu::csr_row_lanes::workgroup);
        exercise(csr,scalar_cg,"scalar-row CSR PCG",gpu::csr_row_lanes::scalar);
        exercise(dense,gemv,"dense PCG",gpu::csr_row_lanes::workgroup);
    }
}
template<class Device, class Pipeline>
void qualify_csr_cg_schedules(Device& device, const std::filesystem::path& shaders,
                         gpu::cg_pipelines<Pipeline>& kernels, Pipeline& scalar,
                         const gpu::cg_completion_pipelines<Pipeline>* completion = nullptr,
                         const gpu::cg_completion_pipelines<Pipeline>* pcg_completion = nullptr) {
    using gpu::memory;
    std::optional<Pipeline> cg,pcg;
    if (!completion) {
        cg.emplace(device.create_pipeline(gpu::kernel::cg_resident,shaders));
        pcg.emplace(device.create_pipeline(gpu::kernel::pcg_resident,shaders));
    }
    auto init=device.create_pipeline(gpu::kernel::pcg_init,shaders);
    auto control=device.create_pipeline(gpu::kernel::pcg_control,shaders);
    auto update=device.create_pipeline(gpu::kernel::pcg_update,shaders);
    const auto upload=[&](const auto& values) {
        using T=typename std::decay_t<decltype(values)>::value_type;
        auto host=gpu::allocate<T>(device,values.size(),memory::upload);
        auto resident=gpu::allocate<T>(device,values.size(),memory::device);
        host.write(values);
        device.begin(); gpu::copy(device,host.view(),resident.view()); device.submit();
        return resident;
    };
    struct fixture { unsigned n, budget; bool exact_initial, indefinite; };
    const std::array tests = completion ?
        std::array{fixture{257,0,false,false},fixture{257,1,false,false},
                   fixture{256,32,false,false},fixture{257,32,true,false},
                   fixture{65535,32,false,false},fixture{257,32,false,true}} :
        std::array{fixture{17,0,false,false},fixture{129,1,false,false},
                   fixture{1,32,false,false},fixture{17,32,true,false},
                   fixture{256,32,false,false},fixture{1,32,false,true}};
    for (auto test : tests) {
        const auto n=test.n;
        std::vector<std::uint32_t> offsets(n+1),columns;
        std::vector<float> values,expected(n),rhs(n),initial(n),inverse(n);
        for (unsigned i=0;i<n;++i) {
            expected[i]=float(int(i%17)-8)/8.f;
            initial[i]=test.exact_initial ? expected[i] : float(int(i%5)-2)/16.f;
        }
        for (unsigned r=0;r<n;++r) {
            const float diagonal=test.indefinite ? -4.f : r%3==0 ? 8.f : 4.f;
            inverse[r]=1.f/std::abs(diagonal);
            const auto add=[&](unsigned col,float value) {
                columns.push_back(col); values.push_back(value); rhs[r]+=value*expected[col];
            };
            if (r) add(r-1,-1.f);
            add(r,diagonal);
            if (r+1<n) add(r+1,-1.f);
            offsets[r+1]=static_cast<std::uint32_t>(columns.size());
        }
        gpu::validate_csr(n,n,offsets,columns);
        auto o=upload(offsets),i=upload(columns);
        auto v=upload(values),b=upload(rhs),inv=upload(inverse),source=upload(initial);
        auto x=gpu::allocate<float>(device,n,memory::device);
        auto rx=gpu::allocate<float>(device,n,memory::readback);
        auto state=gpu::allocate<iteration_state>(device,1,memory::device);
        auto rs=gpu::allocate<iteration_state>(device,1,memory::readback);
        const gpu::csr_view matrix(n,o.view(),i.view(),v.view());
        const gpu::diagonal_preconditioner preconditioner{inv.view(),init,control,update};
        const float tolerance=1e-10f*float(std::max(1u,n/256));
        for (bool preconditioned : {false,true}) {
            gpu::conjugate_gradient<Device,Pipeline,std::remove_cv_t<decltype(matrix)>> reference(
                device,kernels,scalar,matrix,tolerance,x.view(),
                gpu::csr_row_lanes::scalar,
                preconditioned ? std::optional{preconditioner} : std::nullopt);
            const auto observe=[&](auto view) {
                device.begin();
                gpu::copy(device,x.view(),rx.view()); gpu::copy(device,view,rs.view()); device.submit();
                std::array<iteration_state,1> s{}; rs.read(s);
                std::vector<float> observed(n); rx.read(observed);
                return std::pair{s[0],std::move(observed)};
            };
            device.begin(); gpu::copy(device,source.view(),x.view());
            reference.record_init(b.view());
            for (unsigned step=0;step<test.budget;++step) reference.record_step();
            device.submit();
            const auto [baseline,baseline_x]=observe(reference.status_view());
            auto execute=[&] {
                if (completion) {
                    gpu::conjugate_gradient<Device,Pipeline,std::remove_cv_t<decltype(matrix)>> fused(
                        device,kernels,scalar,matrix,tolerance,x.view(),gpu::csr_row_lanes::scalar,
                        preconditioned ? std::optional{preconditioner} : std::nullopt,
                        preconditioned ? pcg_completion : completion);
                    device.begin(); gpu::copy(device,source.view(),x.view());
                    fused.record_init(b.view());
                    for (unsigned step=0;step<test.budget;++step) fused.record_step();
                    device.submit();
                    const auto first=observe(fused.status_view());
                    // Continue terminal execution without restarting the counter.
                    if (first.first.status!=iteration_status::running) {
                        device.begin();
                        for (unsigned step=0;step<4;++step) fused.record_step();
                        device.submit();
                        const auto after=observe(fused.status_view());
                        if (after.first.status!=first.first.status ||
                            after.first.iterations!=first.first.iterations ||
                            after.first.residual_squared!=first.first.residual_squared ||
                            after.first.coefficient!=first.first.coefficient || after.second!=first.second)
                            throw std::runtime_error("fused solver terminal state changed");
                        device.begin(); gpu::copy(device,source.view(),x.view());
                        fused.record_init(b.view());
                        for (unsigned step=0;step<test.budget;++step) fused.record_step();
                        device.submit();
                        const auto restarted=observe(fused.status_view());
                        if (restarted.first.status!=first.first.status ||
                            restarted.first.iterations!=first.first.iterations ||
                            restarted.first.residual_squared!=first.first.residual_squared ||
                            restarted.first.coefficient!=first.first.coefficient || restarted.second!=first.second)
                            throw std::runtime_error("fused solver restart changed");
                    }
                    return first;
                }
                device.begin(); gpu::copy(device,source.view(),x.view());
                if (preconditioned)
                    gpu::record_csr_cg<true>(device,*pcg,matrix,b.view(),x.view(),state.view(),tolerance,test.budget,inv.view());
                else gpu::record_csr_cg(device,*cg,matrix,b.view(),x.view(),state.view(),tolerance,test.budget);
                device.submit();
                return observe(state.view());
            };
            const auto [result,actual]=execute();
            const auto expected_status=test.indefinite ? iteration_status::breakdown :
                test.budget<2 ? iteration_status::running : iteration_status::residual_converged;
            if (result.status!=expected_status || result.status!=baseline.status ||
                result.iterations>test.budget ||
                (result.status==iteration_status::running && result.iterations!=test.budget) ||
                !std::isfinite(result.residual_squared) || result.residual_squared<0 ||
                !std::isfinite(result.coefficient))
                throw std::runtime_error("CSR CG schedule state mismatch");
            if ((test.exact_initial || test.indefinite || !test.budget) &&
                (actual!=initial || result.iterations!=0 || result.coefficient!=0.f))
                throw std::runtime_error("CSR CG schedule initial/terminal preservation mismatch");
            if (result.status==iteration_status::running &&
                (std::abs(result.residual_squared-baseline.residual_squared)>2e-5f*baseline.residual_squared ||
                 std::abs(result.coefficient-baseline.coefficient)>2e-5f*std::abs(baseline.coefficient)))
                throw std::runtime_error("CSR CG schedule active recurrence mismatch");
            double squared=0;
            for (unsigned r=0;r<n;++r) {
                if (!std::isfinite(actual[r]) || std::abs(actual[r]-baseline_x[r])>2e-5f)
                    throw std::runtime_error("CSR CG schedule reference solution mismatch");
                double ax=0;
                for (unsigned j=offsets[r];j<offsets[r+1];++j)
                    ax+=double(values[j])*actual[columns[j]];
                const double error=double(rhs[r])-ax;
                squared+=error*error;
                if (result.status==iteration_status::residual_converged &&
                    std::abs(actual[r]-expected[r])>1e-5f)
                    throw std::runtime_error("CSR CG schedule solution mismatch");
            }
            if (result.status==iteration_status::residual_converged &&
                (result.residual_squared>tolerance || squared>4*double(tolerance)))
                throw std::runtime_error("CSR CG schedule residual mismatch");
        }
    }
    std::cout << (completion ? (completion->update ? "Fused iteration CSR CG/PCG" :
                 "Fused curvature CSR CG/PCG") : "Single-workgroup CSR CG/PCG")
              << ": bounded budget, convergence, breakdown and partial tiles passed\n";
}

template<class Device>
void qualify_csr_cg_batch(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    auto cg=device.create_pipeline(gpu::kernel::cg_resident,shaders);
    auto pcg=device.create_pipeline(gpu::kernel::pcg_resident,shaders);
    const auto upload=[&](const auto& values) {
        using T=typename std::decay_t<decltype(values)>::value_type;
        auto host=gpu::allocate<T>(device,values.size(),memory::upload);
        auto resident=gpu::allocate<T>(device,values.size(),memory::device);
        host.write(values);
        device.begin(); gpu::copy(device,host.view(),resident.view()); device.submit();
        return resident;
    };
    struct fixture { unsigned n,count,budget; bool wide; };
    for (const auto test : {fixture{1,5,32,false},fixture{17,5,32,false},
                            fixture{129,5,32,false},fixture{256,5,32,false},
                            fixture{129,33,64,true},fixture{256,1024,64,true}}) {
        const auto [n,count,limit,wide]=test;
        const csr_cg_batch_fixture data(n,count,true,wide);
        auto o=upload(data.offsets),i=upload(data.columns);
        auto v=upload(data.values),rhs=upload(data.rhs),initial=upload(data.initial),inv=upload(data.inverse);
        auto x=gpu::allocate<float>(device,data.rhs.size(),memory::device);
        auto state=gpu::allocate<iteration_state>(device,count,memory::device);
        auto rx=gpu::allocate<float>(device,data.rhs.size(),memory::readback);
        auto rs=gpu::allocate<iteration_state>(device,count,memory::readback);
        std::vector<float> actual(data.rhs.size());
        std::vector<iteration_state> states(count);
        constexpr float tolerance=1e-10f;
        const auto record=[&](bool preconditioned,unsigned budget) {
            if (preconditioned)
                gpu::record_csr_cg_batch<true>(device,pcg,o.view(),i.view(),v.view(),rhs.view(),x.view(),
                                               state.view(),tolerance,budget,inv.view());
            else
                gpu::record_csr_cg_batch(device,cg,o.view(),i.view(),v.view(),rhs.view(),x.view(),
                                          state.view(),tolerance,budget);
        };
        const auto observe=[&] {
            gpu::copy(device,x.view(),rx.view()); gpu::copy(device,state.view(),rs.view());
            device.submit(); rx.read(actual); rs.read(states);
        };
        for (bool preconditioned : {false,true}) {
            for (unsigned budget : {0u,limit}) {
                device.begin(); gpu::copy(device,initial.view(),x.view());
                record(preconditioned,budget);
                observe();
                data.verify(n,actual,states,tolerance,budget,true);
            }
            if (n!=129 || !wide) continue;
            // A new resident dispatch starts from the current iterate.
            // Measure the replacement residual independently before continuing.
            device.begin(); gpu::copy(device,initial.view(),x.view());
            record(preconditioned,3);
            observe();
            const auto interrupted=actual;
            const auto before=states;
            if (std::none_of(before.begin()+2,before.end(),[](const auto& s) {
                    return s.status==iteration_status::running && s.iterations==3;
                }))
                throw std::runtime_error("CSR restart fixture did not interrupt a running solve");
            device.begin(); record(preconditioned,0); observe();
            if (actual!=interrupted) throw std::runtime_error("CSR residual replacement changed iterate");
            double max_norm_error=0.,max_recursive_gap=0.;
            for (unsigned system=0;system<count;++system) {
                const auto base=std::size_t(system)*n,first=std::size_t(system)*data.columns.size();
                double squared=0.,rounding_squared=0.;
                for (unsigned r=0;r<n;++r) {
                    double ax=0.,magnitude=std::abs(double(data.rhs[base+r]));
                    for (auto j=data.offsets[r];j<data.offsets[r+1];++j) {
                        const double term=double(data.values[first+j])*actual[base+data.columns[j]];
                        ax+=term; magnitude+=std::abs(term);
                    }
                    const double error=double(data.rhs[base+r])-ax;
                    const double rounding=8*std::numeric_limits<float>::epsilon()*magnitude;
                    squared+=error*error; rounding_squared+=rounding*rounding;
                }
                const auto& state=states[system];
                const double norm=std::sqrt(squared),observed=std::sqrt(double(state.residual_squared));
                const double error=std::abs(observed-norm);
                const auto expected_status=state.residual_squared<=tolerance?
                    iteration_status::residual_converged:iteration_status::running;
                if (state.status!=expected_status || state.iterations || state.coefficient!=0.f ||
                    !(error<=std::sqrt(rounding_squared)+16*std::numeric_limits<float>::epsilon()*norm))
                    throw std::runtime_error("CSR restart residual or state mismatch");
                max_norm_error=std::max(max_norm_error,error);
                max_recursive_gap=std::max(max_recursive_gap,std::abs(observed-
                    std::sqrt(double(before[system].residual_squared))));
            }
            device.begin(); record(preconditioned,limit); observe();
            // Count iterations across both dispatches only for the host
            // qualification; the published count is per recurrence.
            unsigned min_steps=limit+3,max_steps=0;
            for (unsigned system=2;system<count;++system) {
                if (states[system].iterations>limit)
                    throw std::runtime_error("CSR restarted solver exceeded budget");
                states[system].iterations+=before[system].iterations;
                min_steps=std::min(min_steps,states[system].iterations);
                max_steps=std::max(max_steps,states[system].iterations);
            }
            data.verify(n,actual,states,tolerance,limit+3,true);
            if (min_steps==max_steps)
                throw std::runtime_error("CSR restart fixture did not exercise distinct convergence counts");
            std::cout << (preconditioned?"PCG":"CG") << " residual replacement: " << count
                      << " systems, maximum residual norm error " << max_norm_error
                      << ", maximum recursive/recomputed norm gap " << max_recursive_gap
                      << ", successful iteration range " << min_steps << '-' << max_steps << '\n';
        }
    }
    std::cout << "Batched resident CSR CG/PCG: independent coefficients, varied sparsity and conditioning, convergence, breakdown and zero budget passed\n";
}

}

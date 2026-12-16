#ifdef MATHURGY_TEST_D3D12
#include <mathurgy/d3d12/runtime.hpp>
#else
#include <mathurgy/vk/runtime.hpp>
#endif
#include <mathurgy/gpu/gemm.hpp>
#include <mathurgy/gpu/complex.hpp>
#include <mathurgy/gpu/spectral.hpp>
#include <cmath>
#include <complex>
#include <mathurgy/gpu/significand_gemm.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <mathurgy/gpu/conjugate_gradient.hpp>
#include <mathurgy/gpu/direct_solve.hpp>
#include <mathurgy/gpu/qr.hpp>
#include <mathurgy/gpu/hermitian_metric.hpp>
#include <mathurgy/gpu/reduction.hpp>
#include <mathurgy/gpu/sliced_csr.hpp>
#include <mathurgy/gpu/block_csr.hpp>
#include <mathurgy/gpu/spatial.hpp>
#include <mathurgy/gpu/indexed.hpp>
#include <array>
#include <charconv>
#include <iostream>
#include <string_view>
#include <vector>

int main(int argc, char** argv) {
    using namespace mathurgy;
    using gpu::memory;
    try {
        if (argc != 3) throw std::invalid_argument("expected shader directory and adapter index");
        unsigned adapter{};
        const std::string_view index(argv[2]);
        const auto [end, error] = std::from_chars(index.data(), index.data() + index.size(), adapter);
        if (error != std::errc{} || end != index.data() + index.size())
            throw std::invalid_argument("invalid adapter index");
#ifdef MATHURGY_TEST_D3D12
        d3d12::device device(adapter);
#else
        vk::device device(adapter);
#endif
        auto fill = device.create_pipeline(gpu::kernel::fill32, argv[1]);
        auto gemm = gpu::make_gemm_pipelines(device, argv[1], fill);
        auto cg = gpu::make_cg_pipelines(device, argv[1], fill);
        auto scalar_cg = device.create_pipeline(gpu::kernel::csr_cg_scalar, argv[1]);
        auto segmented = gpu::make_segmented_sum_pipelines(device, argv[1], fill);
        constexpr gpu::dimensions d{17, 33, 19};
        constexpr unsigned a_pitch = d.inner + 3;
        std::vector<float> a(d.rows * a_pitch, -12345.f), b(d.inner * d.cols), expected(d.rows * d.cols),
            actual(expected.size());
        for (unsigned r = 0; r < d.rows; ++r)
            for (unsigned k = 0; k < d.inner; ++k)
                a[r * a_pitch + k] = float(int((r * d.inner + k) % 7) - 3);
        for (unsigned i = 0; i < b.size(); ++i) b[i] = float(int(i % 11) - 5);
        float expected_sum = 0;
        for (unsigned r = 0; r < d.rows; ++r)
            for (unsigned c = 0; c < d.cols; ++c) {
                int sum = 0;
                for (unsigned k = 0; k < d.inner; ++k)
                    sum += int(a[r * a_pitch + k]) * int(b[k * d.cols + c]);
                expected[r * d.cols + c] = float(sum);
                expected_sum += float(sum);
            }
        const auto upload = [&](const auto& values) {
            using T = typename std::decay_t<decltype(values)>::value_type;
            auto storage = gpu::allocate<T>(device, values.size(), memory::upload);
            storage.write(values);
            return storage;
        };
        auto ha = upload(a), hb = upload(b);
        auto da = gpu::allocate<float>(device, ha.size(), memory::device);
        auto db = gpu::allocate<float>(device, hb.size(), memory::device);
        auto dc = gpu::allocate<float>(device, expected.size(), memory::device);
        auto total = gpu::allocate<float>(device, 1, memory::device);
        auto read_matrix = gpu::allocate<float>(device, dc.size(), memory::readback);
        auto read_total = gpu::allocate<float>(device, 1, memory::readback);
        auto read_window = gpu::allocate<float>(device, 3, memory::readback);
        try {
            (void)gpu::allocate<float>(device,
                (std::numeric_limits<std::size_t>::max)() / sizeof(float) + 2, memory::device);
            throw std::runtime_error("typed allocation accepted overflowing extent");
        } catch (const std::length_error&) {
        }
        gpu::sum32 sum(device, d.rows * d.cols);

        device.begin();
        gpu::copy(device, ha.view(), da.view());
        gpu::copy(device, hb.view(), db.view());
        gpu::gemm(device, gemm,
            da.matrix({d.rows, d.inner, a_pitch}),
            db.matrix({d.inner, d.cols}),
            dc.matrix({d.rows, d.cols}));
        sum.record(cg.reduce, fill, dc.view(), total.view());
        decltype(&dc.native()) sources[]{&dc.native(), &total.native()};
        device.prepare_copy_sources(sources);
        gpu::copy(device, dc.view(), read_matrix.view());
        gpu::copy(device, dc.view(1, 3), read_window.view());
        gpu::copy(device, total.view(), read_total.view());
        device.submit();

        std::array<float, 1> observed{};
        std::array<float, 3> window{};
        read_matrix.read(actual);
        read_total.read(observed);
        read_window.read(window);
        if (actual != expected || observed[0] != expected_sum ||
            window != std::array{expected[1], expected[2], expected[3]})
            throw std::runtime_error("installed GPU contraction/reduction mismatch");
        std::cout << "Installed GPU consumer: exact dependent pitched GEMM and reduction passed\n";

        {
            auto batch = device.create_pipeline(gpu::kernel::complex_gemm_batch, argv[1]);
            auto split = device.create_pipeline(gpu::kernel::complex_gemv_split, argv[1]);
            auto zero = device.create_pipeline(gpu::kernel::complex_zero, argv[1]);
            auto conjugate = device.create_pipeline(gpu::kernel::complex_conjugate, argv[1]);
            const std::array<complex32,2> x{{{2.f,3.f},{-1.f,2.f}}}, y{{{1.f,-4.f},{3.f,1.f}}};
            auto hx = upload(x), hy = upload(y);
            auto dx = gpu::allocate<complex32>(device, 2, memory::device);
            auto dy = gpu::allocate<complex32>(device, 2, memory::device);
            auto dz = gpu::allocate<complex32>(device, 2, memory::device);
            auto out = gpu::allocate<complex32>(device, 2, memory::readback);
            auto reductions = gpu::make_complex_sum_pipelines(device, argv[1], fill);
            gpu::complex_sum complex_reduce(device,2);
            auto inner = gpu::allocate<complex32>(device,1,memory::device);
            auto read_inner = gpu::allocate<complex32>(device,1,memory::readback);
            auto read_split = gpu::allocate<complex32>(device,1,memory::readback);
            auto partials = gpu::allocate<complex32>(device,
                gpu::complex_column_partials_layout({2,1}).span_size(),memory::device);
            device.begin();
            gpu::copy(device, hx.view(), dx.view());
            gpu::copy(device, hy.view(), dy.view());
            gpu::gemm_batch(device,batch,{1,1,1},2,{1,1,1},dx.view(),dy.view(),dz.view());
            gpu::conjugate(device, conjugate, dz.view(), dx.view());
            complex_reduce.record_dotc(reductions, dx.view(), dz.view(), inner.view());
            gpu::copy(device, inner.view(), read_inner.view());
            gpu::gemv_transpose_split(device,split,reductions.sum,zero,dz.matrix({2,1}),
                dy.view(),inner.view(),partials.view(),gpu::matrix_op::adjoint);
            gpu::copy(device,inner.view(),read_split.view());
            gpu::copy(device, dx.view(), out.view());
            device.submit();
            std::array<complex32,2> actual{};
            out.read(actual);
            std::array<complex32,1> observed{};
            read_inner.read(observed);
            std::array<complex32,1> split_result{};
            read_split.read(split_result);
            if (actual != std::array<complex32,2>{{{14.f,5.f},{-5.f,-5.f}}} ||
                observed[0] != complex32{171.f,-190.f} || split_result[0] != complex32{24.f,-71.f})
                throw std::runtime_error("installed complex contraction composition mismatch");
        }
        std::cout << "Installed GPU consumer: dependent complex batch, Hermitian product and adjoint passed\n";
        {
            // On periods 2*pi, cos(x)*cos(y) has eigenvalue 2.
            const std::array<gpu::fft_grid_axis,1> axes{{{4,gpu::fft_axis_access::transposed}}};
            const gpu::fft_grid_plan<real_fft_plan> grid(real_fft_plan(4),axes,1);
            const std::array<double,2> periods{2*std::numbers::pi,2*std::numbers::pi};
            const std::array<float,16> solution{1,0,-1,0, 0,0,0,0, -1,0,1,0, 0,0,0,0};
            std::array<float,16> source{};
            for (std::size_t i=0;i<source.size();++i) source[i]=3.f+2.f*solution[i];
            auto hs=upload(source), hd=upload(gpu::periodic_poisson_diagonal(grid,periods));
            auto hr=upload(grid.contiguous_plan().coefficients());
            auto ds=gpu::allocate<float>(device,source.size(),memory::device);
            auto du=gpu::allocate<float>(device,solution.size(),memory::device);
            auto dd=gpu::allocate<float>(device,grid.spectrum_elements_per_grid(),memory::device);
            auto dr=gpu::allocate<complex32>(device,4,memory::device);
            auto spectrum=gpu::allocate<complex32>(device,grid.spectrum_layout().span_size(),memory::device);
            auto w0=gpu::allocate<complex32>(device,grid.workspace_elements(),memory::device);
            auto w1=gpu::allocate<complex32>(device,grid.workspace_elements(),memory::device);
            auto out=gpu::allocate<float>(device,solution.size(),memory::readback);
            const std::array coeff{dr.view(),dr.view()};
            const std::array workspace{w0.view(),w1.view()};
            auto forward=device.create_pipeline(gpu::kernel::fft_real_forward,argv[1]);
            auto inverse=device.create_pipeline(gpu::kernel::fft_real_inverse,argv[1]);
            auto rows=device.create_pipeline(gpu::kernel::fft_mixed,argv[1]);
            auto columns=device.create_pipeline(gpu::kernel::fft_mixed_columns,argv[1]);
            auto transpose=device.create_pipeline(gpu::kernel::matrix_transpose_64,argv[1]);
            auto diagonal=device.create_pipeline(gpu::kernel::spectral_diagonal,argv[1]);
            device.begin();
            gpu::copy(device,hs.view(),ds.view()); gpu::copy(device,hd.view(),dd.view());
            gpu::copy(device,hr.view(),dr.view());
            gpu::fft_grid<fft_direction::forward>(device,forward,rows,columns,transpose,grid,coeff,
                ds.matrix(grid.signal_layout()),spectrum.matrix(grid.spectrum_layout()),workspace,fft_normalization::none);
            gpu::apply_spectral_diagonal(device,diagonal,grid,dd.view(),spectrum.matrix(grid.spectrum_layout()));
            gpu::fft_grid<fft_direction::inverse>(device,inverse,rows,columns,transpose,grid,coeff,
                spectrum.matrix(grid.spectrum_layout()),du.matrix(grid.signal_layout()),workspace,fft_normalization::by_length);
            gpu::copy(device,du.view(),out.view());
            device.submit();
            std::array<float,16> actual{};
            out.read(actual);
            for (std::size_t i=0;i<actual.size();++i)
                if (!std::isfinite(actual[i]) || std::abs(actual[i]-solution[i])>2e-5f)
                    throw std::runtime_error("installed periodic Poisson mismatch");
            std::cout << "Installed GPU consumer: resident periodic Poisson passed\n";
        }

        {
            using enum field_boundary;
            const field_layout image{{4,2,1},4,8}, padded{{6,4,1},6,24};
            const gpu::spatial_window interior{{3,3},{1,1},{1,1},{0,0},{zero,zero},1};
            const gpu::spatial_window periodic_window{{3,3},{1,1},{1,1},{1,1},{periodic,periodic},1};
            const std::array<float,8> pixels{1,2,3,4,5,6,7,8};
            const std::array<float,9> taps{1,1,1,1,1,1,1,1,1};
            const std::array<float,4> coefficients{1,2,-1,1};
            const std::array<std::uint32_t,2> offsets{0,1};
            const std::array<std::uint32_t,1> indices{0};
            gpu::validate_csr(1,1,offsets,indices);
            auto hp=upload(pixels), ht=upload(taps), hc=upload(coefficients);
            auto ho=upload(offsets), hi=upload(indices);
            auto p=gpu::allocate<float>(device,pixels.size(),memory::device);
            auto t=gpu::allocate<float>(device,taps.size(),memory::device);
            auto c=gpu::allocate<float>(device,coefficients.size(),memory::device);
            auto o=gpu::allocate<std::uint32_t>(device,offsets.size(),memory::device);
            auto i=gpu::allocate<std::uint32_t>(device,indices.size(),memory::device);
            auto h=gpu::allocate<float>(device,padded.span_size(),memory::device);
            auto field=gpu::allocate<float>(device,image.span_size(),memory::device);
            auto result=gpu::allocate<float>(device,image.span_size(),memory::device);
            auto read_result=gpu::allocate<float>(device,image.span_size(),memory::readback);
            auto halo=device.create_pipeline(gpu::kernel::materialize_halo,argv[1]);
            auto spatial=device.create_pipeline(gpu::kernel::spatial_contract,argv[1]);
            auto blocks=device.create_pipeline(gpu::kernel::block_spmm,argv[1]);
            const gpu::block_csr_topology topology(1,2,2,o.view(),i.view());
            device.begin();
            gpu::copy(device,hp.view(),p.view()); gpu::copy(device,ht.view(),t.view());
            gpu::copy(device,hc.view(),c.view()); gpu::copy(device,ho.view(),o.view());
            gpu::copy(device,hi.view(),i.view());
            gpu::materialize_halo(device,halo,gpu::field(p.view(),image),
                gpu::field(h.view(),padded),{1,1},{periodic,periodic});
            gpu::spatial_contract(device,spatial,gpu::field(h.view(),padded),
                t.matrix({1,9}),gpu::field(field.view(),image),interior);
            gpu::block_spmm(device,blocks,fill,topology,c.view(),field.matrix({2,4}),result.matrix({2,4}));
            gpu::copy(device,result.view(),read_result.view());
            device.submit();
            std::array<float,8> actual{};
            read_result.read(actual);
            if (actual!=std::array<float,8>{111,102,129,120,-12,-12,-12,-12})
                throw std::runtime_error("installed spatial/block sparse composition mismatch");

            const std::array<std::uint32_t,2> packed_pixels{0x04030201u,0x08070605u};
            const std::array<std::uint32_t,3> packed_taps{0x01010101u,0x01010101u,1u};
            const field_layout packed{{1,2,1},1,2};
            auto hpi=upload(packed_pixels), hti=upload(packed_taps);
            auto pi=gpu::allocate<std::uint32_t>(device,packed_pixels.size(),memory::device);
            auto ti=gpu::allocate<std::uint32_t>(device,packed_taps.size(),memory::device);
            auto qi=gpu::allocate<std::uint32_t>(device,packed.span_size(),memory::device);
            auto rq=gpu::allocate<std::uint32_t>(device,packed.span_size(),memory::readback);
            auto fused=device.create_pipeline(gpu::kernel::spatial_contract_requantize_i8,argv[1]);
            device.begin();
            gpu::copy(device,hpi.view(),pi.view()); gpu::copy(device,hti.view(),ti.view());
            gpu::spatial_contract_requantize_i8(device,fused,pi.view(),image,ti.view(),{1,9},
                gpu::field(qi.view(),packed),4,periodic_window,1,1,0);
            gpu::copy(device,qi.view(),rq.view());
            device.submit();
            std::array<std::uint32_t,2> codes{};
            rq.read(codes);
            if (codes!=std::array<std::uint32_t,2>{0x181a1516u,0x12140f10u})
                throw std::runtime_error("installed fused integer spatial mismatch");
            std::cout << "Installed GPU consumer: spatial/block sparse composition and fused INT8 passed\n";
        }

        // Full-width signed significands and explicit resident exact results.
        const auto qualify_significands = [&]<unsigned Bits, class T, class R>(T maximum, R positive, R negative) {
            auto pipeline = gpu::make_significand_gemm_pipeline<Bits>(device, argv[1], fill,
                gpu::significand_arithmetic::limb32);
            std::vector<T> lhs(256, maximum), rhs(256, maximum);
            std::fill(lhs.begin()+128, lhs.end(), -maximum);
            auto la = upload(lhs), rb = upload(rhs);
            auto aa = gpu::allocate<T>(device, 256, memory::device);
            auto bb = gpu::allocate<T>(device, 256, memory::device);
            auto cc = gpu::allocate<R>(device, 256, memory::device);
            auto rr = gpu::allocate<R>(device, 256, memory::readback);
            auto empty_a = gpu::allocate<T>(device, 0, memory::device);
            auto empty_b = gpu::allocate<T>(device, 0, memory::device);
            std::vector<R> result(256);
            try {
                gpu::gemm_significands(device, pipeline, aa.matrix({8,32}), bb.matrix({32,8}), cc.matrix({8,8}));
                throw std::runtime_error("installed significand GEMM accepted incomplete tiles");
            } catch (const std::invalid_argument&) {
            }
            device.begin();
            gpu::copy(device, la.view(), aa.view()); gpu::copy(device, rb.view(), bb.view());
            gpu::gemm_significands(device, pipeline, aa.matrix({16,16}), bb.matrix({16,16}), cc.matrix({16,16}));
            gpu::copy(device, cc.view(), rr.view());
            device.submit();
            rr.read(result);
            for (unsigned i = 0; i < 256; ++i)
                if (result[i] != (i < 128 ? positive : negative))
                    throw std::runtime_error("installed significand GEMM mismatch");
            device.begin();
            gpu::gemm_significands(device, pipeline, empty_a.matrix({16,0}),
                empty_b.matrix({0,16}), cc.matrix({16,16}));
            gpu::copy(device, cc.view(), rr.view());
            device.submit();
            rr.read(result);
            for (const auto& value : result)
                if (value != R{}) throw std::runtime_error("installed empty significand GEMM mismatch");
        };
        constexpr std::int64_t m24 = 0xffffff, p24 = 16*m24*m24;
        qualify_significands.template operator()<24>(std::int32_t(m24), p24, -p24);
        qualify_significands.template operator()<53>((std::int64_t(1)<<53)-1,
            limbs128{0x10,0,0,0xfc00,0xffff,0xffff,0x3fff,0},
            limbs128{0xfff0,0xffff,0xffff,0x03ff,0,0,0xc000,0xffff});
        std::cout << "Installed GPU consumer: exact significand GEMM and zero-inner identity passed\n";

        // The empty domain overwrites a nonzero resident scalar with the sum identity.
        const std::array<std::uint32_t, 2> empty_offsets{0, 0};
        auto empty_upload = gpu::allocate<float>(device, 0, memory::upload);
        auto empty = gpu::allocate<float>(device, 0, memory::device);
        auto empty_readback = gpu::allocate<float>(device, 0, memory::readback);
        empty_upload.write({});
        if (empty.size() || empty.view().size()) throw std::runtime_error("nonempty zero allocation");
        auto he = upload(empty_offsets);
        auto de = gpu::allocate<std::uint32_t>(device, he.size(), memory::device);
        auto read_seed = gpu::allocate<float>(device, 1, memory::readback);
        device.begin();
        gpu::copy(device, he.view(), de.view());
        gpu::copy(device, empty_upload.view(), empty.view());
        gpu::copy(device, empty.view(), empty_readback.view());
        gpu::fill32(device, segmented.fill, total.view(), 12345.f);
        gpu::copy(device, total.view(), read_seed.view());
        gpu::segmented_sum(device, segmented, empty.view(),
            de.view(), total.view());
        gpu::copy(device, total.view(), read_total.view());
        device.submit();
        empty_readback.read({});
        read_total.read(observed);
        std::array<float, 1> seed{};
        read_seed.read(seed);
        if (seed[0] != 12345.f || observed[0] != 0.f)
            throw std::runtime_error("installed fill/empty segmented sum mismatch");

        gpu::sum32 empty_sum(device, 0);
        device.begin();
        gpu::fill32(device, fill, total.view(), 12345.f);
        empty_sum.record(cg.reduce, fill, empty.view().subview(0, 0), total.view());
        gpu::copy(device, total.view(), read_total.view());
        device.submit();
        read_total.read(observed);
        if (observed[0] != 0.f) throw std::runtime_error("installed empty sum mismatch");

        // Solve a diagonal system across a reduction tile boundary.
        constexpr unsigned n = 257;
        std::vector<std::uint32_t> offsets(n + 1), columns(n);
        std::vector<float> values(n, 2.f), rhs(n), x(n, 0.f), solution(n);
        for (unsigned i = 0; i < n; ++i) {
            offsets[i] = columns[i] = i;
            solution[i] = float(int(i % 7) - 3);
            rhs[i] = 2.f * solution[i];
        }
        offsets[n] = n;
        gpu::validate_csr(n, n, offsets, columns);
        const auto start = device.storage_alignment() / sizeof(float);
        const auto guarded = [start](auto data) {
            using T = typename decltype(data)::value_type;
            data.insert(data.begin(), start, T{12345});
            data.push_back(T{12345});
            return data;
        };
        auto ho = upload(guarded(offsets)), hc = upload(guarded(columns));
        auto hv = upload(guarded(values)), hr = upload(guarded(rhs)), hx = upload(guarded(x));
        auto o = gpu::allocate<std::uint32_t>(device, ho.size(), memory::device);
        auto c = gpu::allocate<std::uint32_t>(device, hc.size(), memory::device);
        auto v = gpu::allocate<float>(device, hv.size(), memory::device);
        auto r = gpu::allocate<float>(device, hr.size(), memory::device);
        auto dx = gpu::allocate<float>(device, hx.size(), memory::device);
        auto rx = gpu::allocate<float>(device, hx.size(), memory::readback);
        auto rs = device.allocate(sizeof(iteration_state), memory::readback);
        const gpu::csr_view matrix(n, o.view(start, n + 1), c.view(start, n), v.view(start, n));
        const auto rhs_view = r.view(start, n);
        gpu::conjugate_gradient solver(device, cg, scalar_cg, matrix, 0.f, dx.view(start, n), gpu::csr_row_lanes::scalar);
        device.begin();
        gpu::copy(device, ho.view(), o.view()); gpu::copy(device, hc.view(), c.view());
        gpu::copy(device, hv.view(), v.view()); gpu::copy(device, hr.view(), r.view());
        gpu::copy(device, hx.view(), dx.view());
        solver.record_init(rhs_view);
        for (unsigned i = 0; i < 3; ++i) solver.record_step();
        solver.record_residual_sq(rhs_view, total.view());
        gpu::copy(device, dx.view(), rx.view());
        device.copy(solver.status_view().bytes(), gpu::buffer_range(rs));
        gpu::copy(device, total.view(), read_total.view());
        device.submit();
        std::array<iteration_state, 1> state{};
        x.resize(start + n + 1);
        rx.read(x);
        rs.read(std::as_writable_bytes(std::span(state)));
        read_total.read(observed);
        if (x != guarded(solution) || state[0].status != iteration_status::residual_converged ||
            state[0].iterations != 1 || state[0].residual_squared != 0 || observed[0] != 0)
            throw std::runtime_error("installed GPU CG mismatch");
        std::cout << "Installed GPU consumer: exact resident CG with guarded CSR and solution views passed\n";

        // Compose prepared sparse multiplication, a fused vector expression
        // and destination-owned aggregation over the solved resident vector.
        const gpu::sliced_csr_topology topology(n,n,offsets,columns);
        gpu::sliced_csr_storage staged_topology(device,topology,memory::upload);
        gpu::sliced_csr_storage resident_topology(device,topology,memory::device);
        auto packed = gpu::allocate<float>(device,topology.packed_slots(),memory::device);
        auto product = gpu::allocate<float>(device,n,memory::device);
        auto contribution = gpu::allocate<float>(device,n,memory::device);
        auto pack_values = device.create_pipeline(gpu::kernel::csr_pack_sliced_tiled,argv[1]);
        auto sliced_spmv = device.create_pipeline(gpu::kernel::csr_spmv_sliced,argv[1]);
        auto fused = device.create_pipeline(gpu::kernel::vector_combine_add_fp32,argv[1]);
        auto gather = device.create_pipeline(gpu::kernel::indexed_gather_fp32,argv[1]);
        auto finish = device.create_pipeline(gpu::kernel::indexed_finish_fp32,argv[1]);

        constexpr unsigned destinations = 6;
        std::vector<std::uint32_t> keys(n), incidence(n), boundaries(destinations+1);
        std::array<float,destinations> aggregate_reference{}, aggregate_observed{};
        for (unsigned i=0;i<n;++i) {
            keys[i]=i%5;
            aggregate_reference[keys[i]]+=3.f*solution[i];
        }
        gpu::prepare_indexed(keys,boundaries,incidence);
        std::vector<std::uint32_t> tiles(gpu::indexed_tile_count(boundaries)+1),
                                   destination_tiles(boundaries.size());
        gpu::prepare_indexed_tiles(boundaries,tiles,destination_tiles);
        auto ht=upload(tiles), hi=upload(incidence), hdt=upload(destination_tiles);
        auto tile_offsets=gpu::allocate<std::uint32_t>(device,ht.size(),memory::device);
        auto incidence_storage=gpu::allocate<std::uint32_t>(device,hi.size(),memory::device);
        auto destination_tile_storage=gpu::allocate<std::uint32_t>(device,hdt.size(),memory::device);
        auto partial=gpu::allocate<float>(device,tiles.size()-1,memory::device);
        auto aggregate=gpu::allocate<float>(device,destinations,memory::device);
        auto read_aggregate=gpu::allocate<float>(device,destinations,memory::readback);
        device.begin();
        resident_topology.record_copy_from(device,staged_topology);
        resident_topology.record_pack_values<true>(device,pack_values,matrix.offsets(),matrix.values(),packed.view());
        resident_topology.record_spmv(device,sliced_spmv,fill,packed.view(),dx.view(start,n),product.view());
        gpu::axpby_add(device,fused,2.f,product.view(),-1.f,rhs_view,dx.view(start,n),contribution.view());
        gpu::copy(device,ht.view(),tile_offsets.view());
        gpu::copy(device,hi.view(),incidence_storage.view());
        gpu::copy(device,hdt.view(),destination_tile_storage.view());
        gpu::indexed_reduce_tiled(device,gather,finish,fill,gpu::indexed_operation::sum,
            contribution.view(),incidence_storage.view(),tile_offsets.view(),destination_tile_storage.view(),
            partial.view(),aggregate.view());
        gpu::copy(device,aggregate.view(),read_aggregate.view());
        device.submit();
        read_aggregate.read(aggregate_observed);
        if (aggregate_observed!=aggregate_reference)
            throw std::runtime_error("installed sparse composition mismatch");
        std::cout << "Installed GPU consumer: prepared sparse/fused/indexed composition passed\n";

        // A lower-triangle SPD input and two independently pitched RHS columns.
        const std::array<float,5> spd{4.f,12345.f,12345.f,2.f,5.f};
        const std::array<float,5> right{8.f,-4.f,12345.f,12.f,6.f};
        const std::array<float,5> expected_factor{2.f,12345.f,12345.f,1.f,2.f};
        const std::array<float,5> expected_solution{1.f,-2.f,12345.f,2.f,2.f};
        auto h_factor = upload(spd), h_rhs = upload(right);
        auto factor = gpu::allocate<float>(device,spd.size(),memory::device);
        auto direct_rhs = gpu::allocate<float>(device,right.size(),memory::device);
        auto read_factor = gpu::allocate<float>(device,spd.size(),memory::readback);
        auto read_rhs = gpu::allocate<float>(device,right.size(),memory::readback);
        auto direct_status = gpu::allocate<std::uint32_t>(device,1,memory::device);
        auto read_status = gpu::allocate<std::uint32_t>(device,1,memory::readback);
        auto cholesky = gpu::make_cholesky_pipelines(device,argv[1],fill);
        auto triangular = gpu::make_triangular_pipelines(device,argv[1],fill);
        device.begin();
        gpu::copy(device,h_factor.view(),factor.view());
        gpu::copy(device,h_rhs.view(),direct_rhs.view());
        gpu::cholesky_factor(device,cholesky,factor.matrix({2,2,3}),direct_status.view());
        gpu::cholesky_solve(device,triangular,factor.matrix({2,2,3}),direct_rhs.matrix({2,2,3}),direct_status.view());
        gpu::copy(device,factor.view(),read_factor.view());
        gpu::copy(device,direct_rhs.view(),read_rhs.view());
        gpu::copy(device,direct_status.view(),read_status.view());
        device.submit();
        std::array<float,5> observed_factor{}, observed_solution{};
        std::array<std::uint32_t,1> observed_status{};
        read_factor.read(observed_factor); read_rhs.read(observed_solution); read_status.read(observed_status);
        if (observed_status[0]!=gpu::no_invalid_pivot || observed_factor!=expected_factor ||
            observed_solution!=expected_solution)
            throw std::runtime_error("installed GPU direct solve mismatch");
        std::cout << "Installed GPU consumer: exact resident Cholesky and triangular solves passed\n";

        {
            const std::array<float,8> a{2,1,1,2,2,1,1,2};
            const std::array<float,4> b{6,4,4,4}; // A*[2,1] + [1,0,-1,0]
            auto ha=upload(a),hb=upload(b);
            auto da=gpu::allocate<float>(device,a.size(),memory::device);
            auto db=gpu::allocate<float>(device,b.size(),memory::device);
            auto tau=gpu::allocate<float>(device,2,memory::device);
            auto status=gpu::allocate<std::uint32_t>(device,1,memory::device);
            auto rb=gpu::allocate<float>(device,b.size(),memory::readback);
            auto rs=gpu::allocate<std::uint32_t>(device,1,memory::readback);
            auto qr=device.create_pipeline(gpu::kernel::qr_factor,argv[1]);
            auto validate=device.create_pipeline(gpu::kernel::qr_validate,argv[1]);
            auto solve=device.create_pipeline(gpu::kernel::qr_least_squares,argv[1]);
            device.begin();
            gpu::copy(device,ha.view(),da.view()); gpu::copy(device,hb.view(),db.view());
            gpu::qr_factor(device,qr,da.matrix({4,2}),tau.matrix({1,2}));
            gpu::qr_least_squares(device,validate,solve,da.matrix({4,2}),tau.matrix({1,2}),
                db.matrix({4,1}),status.view(),1e-5f);
            gpu::copy(device,db.view(),rb.view()); gpu::copy(device,status.view(),rs.view());
            device.submit();
            std::array<float,4> x{}; std::array<std::uint32_t,1> code{};
            rb.read(x); rs.read(code);
            if (code[0]!=gpu::no_invalid_pivot ||
                !(std::abs(x[0]-2.f)<=1e-5f && std::abs(x[1]-1.f)<=1e-5f &&
                  std::abs(x[2]*x[2]+x[3]*x[3]-2.f)<=1e-5f))
                throw std::runtime_error("installed QR least squares mismatch");
        }
        {
            // S = diag(1,4); S^-1/2 H S^-1/2 = [2,-i;i,2].
            const std::array<complex32,4> h{{{2,0},{0,0},{0,2},{8,0}}},
                s{{{1,0},{0,0},{0,0},{4,0}}};
            auto hh=upload(h),hs=upload(s);
            auto a=gpu::allocate<complex32>(device,4,memory::device);
            auto metric=gpu::allocate<complex32>(device,4,memory::device);
            auto l=gpu::allocate<complex32>(device,4,memory::device);
            auto reduced=gpu::allocate<complex32>(device,4,memory::device);
            auto v=gpu::allocate<complex32>(device,4,memory::device);
            auto values=gpu::allocate<float>(device,2,memory::device);
            auto status=gpu::allocate<gpu::eigen_status>(device,1,memory::device);
            auto ms=gpu::allocate<std::uint32_t>(device,1,memory::device);
            auto rv=gpu::allocate<complex32>(device,4,memory::readback);
            auto rd=gpu::allocate<float>(device,2,memory::readback);
            auto rs=gpu::allocate<gpu::eigen_status>(device,1,memory::readback);
            auto rm=gpu::allocate<std::uint32_t>(device,1,memory::readback);
            auto chol=device.create_pipeline(gpu::kernel::hermitian_cholesky,argv[1]);
            auto congruence=device.create_pipeline(gpu::kernel::hermitian_congruence,argv[1]);
            auto eigen=device.create_pipeline(gpu::kernel::hermitian_eigen_metric,argv[1]);
            auto back=device.create_pipeline(gpu::kernel::hermitian_backtransform,argv[1]);
            device.begin();
            gpu::copy(device,hh.view(),a.view()); gpu::copy(device,hs.view(),metric.view());
            gpu::generalized_hermitian_eigen(device,chol,congruence,eigen,back,a.matrix({2,2}),
                metric.matrix({2,2}),l.matrix({2,2}),reduced.matrix({2,2}),values.matrix({1,2}),
                v.matrix({2,2}),ms.view(),status.view(),2e-6f,32);
            gpu::copy(device,v.view(),rv.view()); gpu::copy(device,values.view(),rd.view());
            gpu::copy(device,status.view(),rs.view()); gpu::copy(device,ms.view(),rm.view());
            device.submit();
            std::array<float,2> d{}; std::array<complex32,4> x{};
            std::array<gpu::eigen_status,1> state{}; std::array<std::uint32_t,1> code{};
            rd.read(d); rv.read(x); rs.read(state); rm.read(code);
            if (code[0]!=gpu::no_invalid_pivot || !state[0].converged ||
                !(std::abs(d[0]-1.f)<=1e-5f && std::abs(d[1]-3.f)<=1e-5f))
                throw std::runtime_error("installed generalized eigen spectrum");
            for (unsigned j=0;j<2;++j) {
                const std::complex<double> u(x[j].real,x[j].imag),w(x[j+2].real,x[j+2].imag),i(0,1);
                if (!(std::abs((2.-d[j])*u-2.*i*w)<=1e-5 &&
                      std::abs(2.*i*u+(8.-4.*d[j])*w)<=1e-5 &&
                      std::abs(std::norm(u)+4.*std::norm(w)-1.)<=1e-5))
                    throw std::runtime_error("installed generalized eigen residual");
            }
        }
        std::cout << "Installed GPU consumer: QR least squares and generalized Hermitian eigensystem passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

#pragma once
#include "gemm_cases.hpp"
#include <chrono>
#include <random>
#include <iomanip>
#include <optional>

namespace mathurgy::qualification {

// H3: equal exact integer contracts with bounded temporary storage.
// Signed 15-bit operands in packed int16 storage, complete matrix tiles.
template<class Device>
void benchmark_wide_matrix(Device& device, const std::filesystem::path& shaders,
                           gpu::kernel byte_kernel, unsigned tile,
                           std::optional<gpu::kernel> direct_packed = std::nullopt) {
    using gpu::memory;
    using clock = std::chrono::steady_clock;
    using buffer = decltype(device.allocate(4, memory::device));
    auto encode = device.create_pipeline(gpu::kernel::matrix_encode_int8, shaders);
    auto scalar = device.create_pipeline(gpu::kernel::gemm_int15_exact, shaders);
    auto matrix = device.create_pipeline(byte_kernel, shaders);
    auto digits = device.create_pipeline(gpu::kernel::matrix_accumulate_digit, shaders);
    auto residues = device.create_pipeline(gpu::kernel::matrix_accumulate_residue, shaders);
    std::optional<decltype(matrix)> packed, packed_blocked, fused, fused_blocked;
    if (direct_packed) {
        packed.emplace(device.create_pipeline(*direct_packed, shaders));
        packed_blocked.emplace(device.create_pipeline(gpu::kernel::gemm_int15_dot4_blocked, shaders));
    }
    if (byte_kernel == gpu::kernel::cooperative_int8_blocked) {
        fused.emplace(device.create_pipeline(gpu::kernel::wide_int15_cooperative, shaders));
        fused_blocked.emplace(device.create_pipeline(gpu::kernel::wide_int15_cooperative_blocked, shaders));
    }
    std::cout << std::setprecision(17)
              << "operation,rows,cols,inner,pattern,method,channels,scratch_bytes,sample,gpu_ms,wall_ms\n";

    const auto test = [&](gpu::dimensions d, unsigned pattern) {
        const unsigned na = d.rows * d.inner, nb = d.inner * d.cols, nc = d.rows * d.cols;
        std::vector<std::int16_t> a(na), b(nb);
        std::mt19937 rng(42);
        for (auto& v : a) v = static_cast<std::int16_t>(int(rng() & 32767u) - 16384);
        for (auto& v : b) v = static_cast<std::int16_t>(int(rng() & 32767u) - 16384);
        if (pattern != 0) {
            std::fill(a.begin(), a.end(), -16384);
            for (unsigned k = 0; k < d.inner; ++k)
                for (unsigned col = 0; col < d.cols; ++col)
                    b[k*d.cols+col] = pattern == 1 ? -16384 : pattern == 2 ? 16383 :
                        (k < d.inner/2 ? -16383 : 16383);
        }
        std::vector<std::int64_t> expected(nc);
        std::vector<std::uint32_t> actual(2 * nc);
        for (unsigned row = 0; row < d.rows; ++row)
            for (unsigned k = 0; k < d.inner; ++k)
                for (unsigned col = 0; col < d.cols; ++col)
                    expected[row*d.cols+col] += std::int64_t(a[row*d.inner+k]) * b[k*d.cols+col];
        auto ha = device.allocate(na*2ull, memory::upload);
        auto hb = device.allocate(nb*2ull, memory::upload);
        auto da = device.allocate(na*2ull, memory::device);
        auto db = device.allocate(nb*2ull, memory::device);
        auto output = device.allocate(nc*8ull, memory::device);
        auto readback = device.allocate(nc*8ull, memory::readback);
        auto seed = device.allocate(nc*8ull, memory::upload);
        std::fill(actual.begin(), actual.end(), 0x55555555u);
        seed.write(std::as_bytes(std::span(actual)));
        ha.write(std::as_bytes(std::span(a))); hb.write(std::as_bytes(std::span(b)));
        device.begin(); device.copy(ha, da); device.copy(hb, db); device.submit();

        const auto measure = [&](const char* name, unsigned channels, std::size_t scratch, auto&& record, bool planar = false) {
            for (unsigned i = 0; i < 4; ++i) {
                device.begin(); device.copy(seed, output); device.submit();
                const auto start = clock::now();
                device.begin(true); record(); device.submit();
                const auto wall = std::chrono::duration<double, std::milli>(clock::now() - start).count();
                const auto gpu = device.elapsed_ms();
                if (!(gpu > 0) || !std::isfinite(gpu) || !(wall > 0) || !std::isfinite(wall))
                    throw std::runtime_error("invalid wide matrix timing");
                device.begin(); device.copy(output, readback); device.submit();
                readback.read(std::as_writable_bytes(std::span(actual)));
                for (unsigned j = 0; j < nc; ++j) {
                    const auto lo = actual[planar ? j : 2*j];
                    const auto hi = actual[planar ? nc+j : 2*j+1];
                    const auto bits = std::uint64_t(lo) | (std::uint64_t(hi) << 32);
                    if (bits != static_cast<std::uint64_t>(expected[j]))
                        throw std::runtime_error(std::string(name) + " exact matrix mismatch at " + std::to_string(j));
                }
                if (i != 0)
                    std::cout << "gemm," << d.rows << ',' << d.cols << ',' << d.inner << ',' << pattern
                              << ',' << name << ',' << channels << ',' << scratch << ',' << i-1
                              << ',' << gpu << ',' << wall << '\n';
            }
        };
        const auto pack = [&](buffer& input, buffer& packed, unsigned n, unsigned mod, unsigned high) {
            buffer* reads[]{&input}; buffer* writes[]{&packed};
            device.dispatch(encode, {(n/4+255)/256}, reads, writes, {n/4, mod, high, 0});
        };
        const auto multiply = [&](buffer& x, buffer& y, buffer& partial) {
            buffer* reads[]{&x,&y}; buffer* writes[]{&partial};
            device.dispatch(matrix, {(d.cols+tile-1)/tile, (d.rows+tile-1)/tile}, reads, writes,
                            {d.rows,d.cols,d.inner,0});
        };
        measure("scalar", 1, 0, [&] {
            buffer* reads[]{&da,&db}; buffer* writes[]{&output};
            device.dispatch(scalar, {d.cols/16,d.rows/16}, reads,writes,{d.rows,d.cols,d.inner,0});
        });
        if (packed) {
            const auto run_packed = [&](const char* name, auto& pipeline, unsigned width) {
                measure(name, 4, 0, [&] {
                    buffer* reads[]{&da,&db}; buffer* writes[]{&output};
                    device.dispatch(pipeline, {d.cols/width,d.rows/width}, reads,writes,{d.rows,d.cols,d.inner,0});
                });
            };
            run_packed("packed_dot4", *packed, 16);
            run_packed("packed_dot4_blocked", *packed_blocked, 32);
        }
        {
            auto a0 = device.allocate(na, memory::device), a1 = device.allocate(na, memory::device);
            auto b0 = device.allocate(nb, memory::device), b1 = device.allocate(nb, memory::device);
            if (fused) {
                const auto run_fused = [&](const char* name, auto& pipeline, unsigned width) {
                    measure(name, 4, 2ull*(na+nb), [&] {
                        pack(da,a0,na,0,0); pack(da,a1,na,0,1);
                        pack(db,b0,nb,0,0); pack(db,b1,nb,0,1);
                        buffer* reads[]{&a0,&a1,&b0,&b1};
                        buffer* writes[]{&output};
                        device.dispatch(pipeline,{d.cols/width,d.rows/width},reads,writes,{d.rows,d.cols,d.inner,0});
                    }, true);
                };
                run_fused("digits_fused", *fused, 16);
                run_fused("digits_fused_blocked", *fused_blocked, 32);
            }
            auto partial = device.allocate(nc*4ull, memory::device);
            measure("digits", 4, 2ull*(na+nb)+4ull*nc, [&] {
                pack(da,a0,na,0,0); pack(da,a1,na,0,1);
                pack(db,b0,nb,0,0); pack(db,b1,nb,0,1);
                buffer* aa[]{&a0,&a1}, *bb[]{&b0,&b1};
                for (unsigned i = 0; i < 2; ++i)
                    for (unsigned j = 0; j < 2; ++j) {
                        multiply(*aa[i],*bb[j],partial);
                        buffer* reads[]{&partial}; buffer* writes[]{&output};
                        device.dispatch(digits,{(nc+255)/256},reads,writes,{nc,8*(i+j),unsigned(i+j==0),0});
                    }
            });
        }
        {
            struct channel { unsigned m, inverse; std::uint64_t prefix; };
            std::vector<channel> channels;
            std::uint64_t product = 1;
            constexpr unsigned primes[]{251,241,239,233,229,227};
            const std::uint64_t required = 2ull*d.inner*16384*16384;
            for (unsigned m : primes) {
                unsigned inverse = 1;
                while ((product % m)*inverse % m != 1) ++inverse;
                channels.push_back({m,inverse,product});
                product *= m;
                if (product > required) break;
            }
            if (product <= required) throw std::runtime_error("insufficient residue range");
            auto ar = device.allocate(na, memory::device), br = device.allocate(nb, memory::device);
            auto partial = device.allocate(nc*4ull, memory::device);
            measure("crt", static_cast<unsigned>(channels.size()), na+nb+4ull*nc, [&] {
                for (const auto& ch : channels) {
                    pack(da,ar,na,ch.m,0); pack(db,br,nb,ch.m,0);
                    multiply(ar,br,partial);
                    const auto final_product = ch.prefix*ch.m == product ? product : 0ull;
                    buffer* reads[]{&partial}; buffer* writes[]{&output};
                    device.dispatch(residues,{(nc+255)/256},reads,writes,
                                    {nc,ch.m,ch.inverse,unsigned(ch.prefix==1),
                                     std::uint32_t(ch.prefix),std::uint32_t(ch.prefix>>32),
                                     std::uint32_t(final_product),std::uint32_t(final_product>>32)});
                }
            });
        }
    };
    for (unsigned pattern = 0; pattern < 4; ++pattern) test({32,32,128},pattern);
    for (const auto d : {gpu::dimensions{64,96,128}, gpu::dimensions{256,256,512},
                         gpu::dimensions{512,512,512}, gpu::dimensions{1024,1024,96},
                         gpu::dimensions{32,32,16384}})
        test(d,0);
}
}

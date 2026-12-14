#pragma once
#include "gemm_cases.hpp"
#include <chrono>
#include <random>
#include <iomanip>
#include <optional>
#include <type_traits>
#include <bit>
#include <mathurgy/core/wide.hpp>
#include <mathurgy/gpu/significand_gemm.hpp>

namespace mathurgy::qualification {

// H3: equal exact integer contracts with bounded temporary storage.
// Complete tiles; signed 15-bit operands or full-width FP32/FP64 significands.
template<unsigned Bits = 15, bool Native = false, class Device>
void benchmark_wide_matrix(Device& device, const std::filesystem::path& shaders,
                           gpu::kernel byte_kernel, unsigned tile,
                           std::optional<gpu::kernel> direct_packed = std::nullopt) {
    static_assert(Bits == 15 || Bits == 24 || Bits == 53);
    static_assert(!Native || Bits != 15);
    constexpr bool Full = Bits != 15, Wide = Bits == 53;
    using gpu::memory;
    using clock = std::chrono::steady_clock;
    using buffer = decltype(device.allocate(4, memory::device));
    using operand = std::conditional_t<Wide, std::int64_t, std::conditional_t<Full, std::int32_t, std::int16_t>>;
    constexpr std::int64_t max_value = Wide ? (std::int64_t(1) << 53)-1 : Full ? 0xffffff : 16383;
    constexpr std::int64_t min_value = Full ? -max_value : -16384;
    constexpr unsigned digit_count = Wide ? 7 : Full ? 4 : 2;
    constexpr unsigned result_words = Wide ? 4 : 2;
    auto encode = device.create_pipeline(Wide ? gpu::kernel::matrix_encode_significand53_int8 :
        Full ? gpu::kernel::matrix_encode_significand_int8 : gpu::kernel::matrix_encode_int8, shaders);
    auto matrix = device.create_pipeline(byte_kernel, shaders);
    std::optional<decltype(matrix)> fill;
    if constexpr (Full) fill.emplace(device.create_pipeline(gpu::kernel::fill32, shaders));
    auto scalar = [&] {
        if constexpr (Full)
            return gpu::make_significand_gemm_pipeline<Bits>(device, shaders, *fill, gpu::significand_arithmetic::limb32);
        else return device.create_pipeline(gpu::kernel::gemm_int15_exact, shaders);
    }();
    auto digits = device.create_pipeline(Wide ? gpu::kernel::matrix_accumulate_digit128 : gpu::kernel::matrix_accumulate_digit, shaders);
    auto residues = device.create_pipeline(Wide ? gpu::kernel::matrix_accumulate_residue128 : gpu::kernel::matrix_accumulate_residue, shaders);
    std::optional<decltype(matrix)> packed, packed_blocked, fused, fused_blocked;
    std::optional<decltype(scalar)> native_int64, native_int64_blocked;
    std::optional<decltype(matrix)> native_fp64;
    if constexpr (Native) {
        native_int64.emplace(gpu::make_significand_gemm_pipeline<Bits>(device, shaders, *fill,
                                                                     gpu::significand_arithmetic::int64));
        if constexpr (!Wide) {
            native_int64_blocked.emplace(gpu::make_significand_gemm_pipeline<Bits>(device, shaders, *fill,
                                                                                 gpu::significand_arithmetic::int64_blocked));
            native_fp64.emplace(device.create_pipeline(gpu::kernel::gemm_significand_fp64, shaders));
        }
    }
    if (direct_packed) {
        packed.emplace(device.create_pipeline(*direct_packed, shaders));
        packed_blocked.emplace(device.create_pipeline(gpu::kernel::gemm_int15_dot4_blocked, shaders));
    }
    if (!Full && byte_kernel == gpu::kernel::cooperative_int8_blocked) {
        fused.emplace(device.create_pipeline(gpu::kernel::wide_int15_cooperative, shaders));
        fused_blocked.emplace(device.create_pipeline(gpu::kernel::wide_int15_cooperative_blocked, shaders));
    }
    std::cout << std::setprecision(17)
              << "operation,rows,cols,inner,pattern,method,channels,scratch_bytes,sample,gpu_ms,wall_ms\n";

    const auto test = [&](gpu::dimensions d, unsigned pattern) {
        const unsigned na = d.rows * d.inner, nb = d.inner * d.cols, nc = d.rows * d.cols;
        std::vector<operand> a(na), b(nb);
        std::mt19937 rng(42);
        const auto random_operand = [&] {
            const auto r = rng();
            if constexpr (Wide) {
                const std::uint64_t m = (std::uint64_t(r & 0x1fffffu) << 32) | rng() | (1ull << 52);
                return operand((r & 0x200000u) ? -std::int64_t(m) : std::int64_t(m));
            } else if constexpr (Full) {
                const int m = int((r & 0x7fffffu) | 0x800000u);
                return operand((r & 0x800000u) ? -m : m);
            } else return operand(int(r & 32767u) - 16384);
        };
        for (auto& v : a) v = random_operand();
        for (auto& v : b) v = random_operand();
        if (pattern != 0) {
            std::fill(a.begin(), a.end(), operand(min_value));
            for (unsigned k = 0; k < d.inner; ++k)
                for (unsigned col = 0; col < d.cols; ++col)
                    b[k*d.cols+col] = operand(pattern == 1 ? min_value : pattern == 2 ? max_value :
                        (k < d.inner/2 ? -max_value : max_value));
            if constexpr (Full) {
                if (pattern == 3) {
                    // One unit survives cancellation of full-width products.
                    a[d.inner/2-1] = 1;
                    a[d.inner-1] = 1;
                    b[(d.inner/2-1)*d.cols] = 0;
                    b[(d.inner-1)*d.cols] = 1;
                }
            }
        }
        using reference = std::conditional_t<Wide, limbs128, std::int64_t>;
        std::vector<reference> expected(nc);
        std::vector<std::uint32_t> actual(result_words * nc);
        for (unsigned row = 0; row < d.rows; ++row)
            for (unsigned k = 0; k < d.inner; ++k)
                for (unsigned col = 0; col < d.cols; ++col) {
                    auto& e = expected[row*d.cols+col];
                    const auto x = a[row*d.inner+k], y = b[k*d.cols+col];
                    if constexpr (Wide) {
                        const auto p = multiply_wide(std::uint64_t(x < 0 ? -x : x),
                                                     std::uint64_t(y < 0 ? -y : y));
                        const bool negative = (x < 0) != (y < 0);
                        int carry = 0;
                        for (unsigned i = 0; i < 8; ++i) {
                            const int v = int(e[i]) + (negative ? -int(p[i]) : int(p[i])) + carry;
                            e[i] = std::uint16_t(v);
                            carry = v < 0 ? -1 : v >> 16;
                        }
                    } else e += std::int64_t(x) * y;
                }
        auto ha = device.allocate(na*sizeof(operand), memory::upload);
        auto hb = device.allocate(nb*sizeof(operand), memory::upload);
        auto da = device.allocate(na*sizeof(operand), memory::device);
        auto db = device.allocate(nb*sizeof(operand), memory::device);
        auto output = device.allocate(nc*4ull*result_words, memory::device);
        auto readback = device.allocate(nc*4ull*result_words, memory::readback);
        auto seed = device.allocate(nc*4ull*result_words, memory::upload);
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
                    bool equal;
                    if constexpr (Wide) {
                        equal = true;
                        for (unsigned i = 0; i < 4; ++i)
                            equal &= actual[4*j+i] == (std::uint32_t(expected[j][2*i]) |
                                                       (std::uint32_t(expected[j][2*i+1]) << 16));
                    } else {
                        const auto lo = actual[planar ? j : 2*j];
                        const auto hi = actual[planar ? nc+j : 2*j+1];
                        const auto bits = std::uint64_t(lo) | (std::uint64_t(hi) << 32);
                        equal = bits == static_cast<std::uint64_t>(expected[j]);
                    }
                    if (!equal)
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
        const auto direct = [&](const char* name, auto& pipeline, unsigned width = 16) {
            measure(name, 1, 0, [&] {
                buffer* reads[]{&da,&db}; buffer* writes[]{&output};
                device.dispatch(pipeline, {d.cols/width,d.rows/width}, reads,writes,{d.rows,d.cols,d.inner,0});
            });
        };
        const auto significands = [&](const char* name, auto& pipeline) {
            measure(name, 1, 0, [&] {
                gpu::gemm_significands(device, pipeline, gpu::matrix<operand>(da, {d.rows,d.inner}),
                    gpu::matrix<operand>(db, {d.inner,d.cols}), gpu::matrix<reference>(output, {d.rows,d.cols}));
            });
        };
        if constexpr (Full) significands("scalar", scalar);
        else direct("scalar", scalar);
        if constexpr (Native) {
            significands("native_int64", *native_int64);
            if constexpr (!Wide) {
                significands("native_int64_blocked", *native_int64_blocked);
                direct("native_fp64_int64", *native_fp64);
            }
        }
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
            std::vector<buffer> aa, bb;
            aa.reserve(digit_count); bb.reserve(digit_count);
            for (unsigned i = 0; i < digit_count; ++i) {
                aa.push_back(device.allocate(na, memory::device));
                bb.push_back(device.allocate(nb, memory::device));
            }
            if (fused) {
                const auto run_fused = [&](const char* name, auto& pipeline, unsigned width) {
                    measure(name, 4, 2ull*(na+nb), [&] {
                        pack(da,aa[0],na,0,0); pack(da,aa[1],na,0,1);
                        pack(db,bb[0],nb,0,0); pack(db,bb[1],nb,0,1);
                        buffer* reads[]{&aa[0],&aa[1],&bb[0],&bb[1]};
                        buffer* writes[]{&output};
                        device.dispatch(pipeline,{d.cols/width,d.rows/width},reads,writes,{d.rows,d.cols,d.inner,0});
                    }, true);
                };
                run_fused("digits_fused", *fused, 16);
                run_fused("digits_fused_blocked", *fused_blocked, 32);
            }
            auto partial = device.allocate(nc*4ull, memory::device);
            measure("digits", digit_count*digit_count, std::size_t(digit_count)*(na+nb)+4ull*nc, [&] {
                for (unsigned i = 0; i < digit_count; ++i) {
                    pack(da,aa[i],na,0,i); pack(db,bb[i],nb,0,i);
                }
                for (unsigned i = 0; i < digit_count; ++i)
                    for (unsigned j = 0; j < digit_count; ++j) {
                        multiply(aa[i],bb[j],partial);
                        buffer* reads[]{&partial}; buffer* writes[]{&output};
                        device.dispatch(digits,{(nc+255)/256},reads,writes,{nc,8*(i+j),unsigned(i+j==0),0});
                    }
            });
        }
        if constexpr (Wide) {
            using words = std::array<std::uint32_t, 4>;
            struct channel { unsigned m, inverse; words prefix; };
            std::vector<channel> channels;
            limbs128 product{1};
            const auto as_words = [](const limbs128& x) {
                words w{};
                for (unsigned i = 0; i < 4; ++i)
                    w[i] = std::uint32_t(x[2*i]) | (std::uint32_t(x[2*i+1]) << 16);
                return w;
            };
            // Product must exceed 2^(107 + ceil(log2(K))).
            const unsigned required_bit = 107 + std::bit_width(d.inner - 1);
            const auto sufficient = [&] {
                for (int i = 7; i >= 0; --i)
                    if (product[i]) return unsigned(16*i) + std::bit_width(product[i]) > required_bit;
                return false;
            };
            constexpr unsigned moduli[]{251,241,239,233,229,227,223,211,199,197,193,191,181,179,173,167};
            for (unsigned m : moduli) {
                unsigned rem = 0;
                for (int i = 7; i >= 0; --i) rem = ((rem << 16) | product[i]) % m;
                unsigned inverse = 1;
                while (rem*inverse % m != 1) ++inverse;
                channels.push_back({m,inverse,as_words(product)});
                unsigned carry = 0;
                for (auto& limb : product) {
                    const unsigned v = unsigned(limb)*m + carry;
                    limb = std::uint16_t(v);
                    carry = v >> 16;
                }
                if (carry) throw std::runtime_error("residue range exceeds 128 bits");
                if (sufficient()) break;
            }
            if (!sufficient()) throw std::runtime_error("insufficient residue range");
            auto ar = device.allocate(na, memory::device), br = device.allocate(nb, memory::device);
            auto partial = device.allocate(nc*4ull, memory::device);
            measure("crt", static_cast<unsigned>(channels.size()), na+nb+4ull*nc, [&] {
                for (std::size_t i = 0; i < channels.size(); ++i) {
                    const auto& ch = channels[i];
                    pack(da,ar,na,ch.m,0); pack(db,br,nb,ch.m,0);
                    multiply(ar,br,partial);
                    const auto final_product = i+1 == channels.size() ? as_words(product) : words{};
                    buffer* reads[]{&partial}; buffer* writes[]{&output};
                    device.dispatch(residues,{(nc+255)/256},reads,writes,
                                    {nc,ch.m,ch.inverse,unsigned(i==0),
                                     ch.prefix[0],ch.prefix[1],ch.prefix[2],ch.prefix[3],
                                     final_product[0],final_product[1],final_product[2],final_product[3]});
                }
            });
        } else {
            struct channel { unsigned m, inverse; std::uint64_t prefix; };
            std::vector<channel> channels;
            std::uint64_t product = 1;
            // Pairwise coprime odd moduli, with a product below 2^64.
            constexpr unsigned narrow_moduli[]{251,241,239,233,229,227};
            constexpr unsigned full_moduli[]{255,253,251,247,241,239,233,229};
            const auto moduli = Full ? std::span<const unsigned>(full_moduli) : std::span<const unsigned>(narrow_moduli);
            const std::uint64_t bound = -std::int64_t(min_value);
            const std::uint64_t required = 2ull*d.inner*bound*bound;
            for (unsigned m : moduli) {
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

#include <mathurgy/core/fixed.hpp>
#include <mathurgy/core/wide.hpp>
#include <mathurgy/aie/target.hpp>
#include <mathurgy/gpu/sliced_csr.hpp>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

using namespace mathurgy;
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
binary decode(format f, std::uint64_t bits) {
    const auto t = traits(f);
    return {bool(bits >> (t.precision-1+t.exponent_bits)),
            static_cast<std::uint16_t>((bits >> (t.precision-1)) & t.max_exponent_field()),
            bits & (t.hidden_bit()-1)};
}

template<class Float, class UInt>
void native_products(format f, std::mt19937_64& rng) {
    static_assert(std::numeric_limits<Float>::is_iec559);
    for (int i = 0; i < 30000; ++i) {
        const auto a = static_cast<UInt>(rng());
        const auto b = static_cast<UInt>(rng());
        const auto c = static_cast<UInt>(rng());
        const Float x = std::bit_cast<Float>(a);
        const Float y = std::bit_cast<Float>(b);
        const Float z = std::bit_cast<Float>(c);
        const auto check = [&](Float ref, arithmetic_result actual, const char* msg) {
            if (!std::isnan(ref))
                require(actual.value == decode(f,std::bit_cast<UInt>(ref)),msg);
        };
        const auto u = decode(f,a), v = decode(f,b), w = decode(f,c);
        check(x*y,multiply(f,u,v),"native product mismatch");
        check(x+y,add(f,u,v),"native sum mismatch");
        check(x-y,subtract(f,u,v),"native difference mismatch");
        check(std::fma(x,y,z),mathurgy::fma(f,u,v,w),"native fused product mismatch");
    }
}

void band_conversion() {
    bf16_dot_accumulator x{};
    x.bands[32] = 65536;
    x.bands[31] = -65536;
    x.bands[32] -= 65535;
    // The upper bands cancel exactly; the lowest product survives.
    x.bands[0] = 1;
    auto r = convert(format::fp64, x);
    require(r.value == binary{false,1023-266,0} && !r.flags.inexact,"band cancellation");
    x.bands[0] = -1;
    r = convert(format::fp64, x);
    require(r.value == binary{true,1023-266,0} && !r.flags.inexact,"negative band cancellation");
    x = {};
    x.bands[16] = 1024;
    r = convert(format::fp32, x);
    require(r.value == binary{false,127,0} && !r.flags.inexact,"band one");
    x.bands[0] = 1;
    r = convert(format::fp32, x);
    require(r.value == binary{false,127,0} && r.flags.inexact,"band sticky bit");
    x = {};
    x.bands[32] = 1;
    r = convert(format::fp32, x);
    require(r.value == binary{false,255,0} && r.flags.overflow && r.flags.inexact,"band overflow");
    x = {};
    x.bands[0] = -1;
    r = convert(format::fp32, x);
    require(r.value == binary{true,0,0} && r.flags.underflow && r.flags.inexact,"band underflow");
}

void fixed_conversion() {
    for (auto f : {format::fp16,format::bf16,format::fp32,format::fp64,format::fp80}) {
        const auto t = traits(f);
        const auto bias = static_cast<std::uint16_t>(t.bias());
        const auto zero = convert(f, fp16_dot_accumulator{});
        require(zero.value == binary{} && !zero.flags.inexact,"fixed zero");
        const auto one = convert(f, fp16_dot_accumulator{{0,65536,0,0}});
        require(one.value == binary{false,bias,0} && !one.flags.inexact,"fixed one");
        const auto negative = convert(f, fp16_dot_accumulator{{0,0xffff0000u,~0u,~0u}});
        require(negative.value == binary{true,bias,0} && !negative.flags.inexact,"fixed negative one");
    }
    fp32_dot_accumulator bands{};
    bands.bands[34] = 1;
    bands.bands[33] = -65536;
    bands.bands[0] = 1;
    const auto residual = convert(format::fp64,bands);
    require(residual.value == binary{false,1023-298,0} && !residual.flags.inexact,"FP32 band cancellation");
    bands.bands[0] = -1;
    require(convert(format::fp64,bands).value == binary{true,1023-298,0},"negative FP32 band cancellation");
    const auto tiny = convert(format::fp16,fp16_dot_accumulator{{1,0,0,0}});
    require(tiny.value == binary{} && tiny.flags.inexact && tiny.flags.underflow,"fixed underflow");
    const auto subnormal_tie = convert(format::fp16,fp16_dot_accumulator{{1u<<23,0,0,0}});
    require(subnormal_tie.value == binary{} && subnormal_tie.flags.inexact && subnormal_tie.flags.underflow,"fixed subnormal tie");
    const auto normal_boundary = convert(format::fp16,fp16_dot_accumulator{{0xff800000u,3,0,0}});
    require(normal_boundary.value == binary{false,1,0} && normal_boundary.flags.inexact &&
            !normal_boundary.flags.underflow,"fixed normal boundary");
    const auto overflow = convert(format::fp16,fp16_dot_accumulator{{0,0xfff00000u,0,0}});
    require(overflow.value == binary{false,31,0} && overflow.flags.overflow && overflow.flags.inexact,"fixed overflow tie");
    const auto even = convert(format::fp32,fp16_dot_accumulator{{1u<<24,65536,0,0}});
    const auto odd = convert(format::fp32,fp16_dot_accumulator{{3u<<24,65536,0,0}});
    const auto above = convert(format::fp32,fp16_dot_accumulator{{(1u<<24)+1,65536,0,0}});
    require(even.value == binary{false,127,0} && even.flags.inexact,"fixed even tie");
    require(odd.value == binary{false,127,2} && odd.flags.inexact,"fixed odd tie");
    require(above.value == binary{false,127,1} && above.flags.inexact,"fixed sticky bit");
    const auto carry = convert(format::fp32,fp16_dot_accumulator{{0xff000000u,0x1ffffu,0,0}});
    require(carry.value == binary{false,128,0} && carry.flags.inexact,"fixed rounding carry");
    const auto minimum = convert(format::fp80,fp16_dot_accumulator{{0,0,0,0x80000000u}});
    require(minimum.value == binary{true,16383+79,0} && !minimum.flags.inexact,"fixed minimum");
}

void sliced_csr_layout() {
    for (unsigned rows=0;rows<=129;++rows) {
        std::vector<std::uint32_t> offsets(rows+1), columns;
        std::vector<float> values;
        for (unsigned row=0;row<rows;++row) {
            const auto length=row/32==1 ? 0u : row%11;
            for (unsigned j=0;j<length;++j) {
                columns.push_back((row+j*3)%7);
                values.push_back(std::bit_cast<float>(0x80000000u | (row*11+j)));
            }
            offsets[row+1]=static_cast<unsigned>(columns.size());
        }
        const gpu::sliced_csr_topology data(rows,7,offsets,columns);
        std::vector<float> packed(data.packed_slots()), refreshed(data.packed_slots());
        data.pack_values(values,packed);
        auto changed=values;
        for (auto& v : changed)
            v=std::bit_cast<float>(std::bit_cast<std::uint32_t>(v)^0x80000000u);
        data.pack_values(changed,refreshed);
        const auto layout=data.layout();
        require(data.rows()==rows && data.cols()==7 && layout.size()==rows+(rows+31)/32,
                "sliced CSR shape");
        std::size_t slots=0;
        for (unsigned first=0;first<rows;first+=32) {
            const auto width=std::min(32u,rows-first);
            unsigned longest=0;
            require(layout[rows+first/32]==slots,"sliced CSR slice offset");
            for (unsigned lane=0;lane<width;++lane) {
                const auto row=first+lane, length=offsets[row+1]-offsets[row];
                require(layout[row]==length,"sliced CSR row length");
                longest=std::max(longest,length);
                for (unsigned j=0;j<length;++j) {
                    const auto dst=slots+j*width+lane;
                    const auto src=offsets[row]+j;
                    require(dst<data.columns().size() && data.columns()[dst]==columns[src] &&
                        std::bit_cast<std::uint32_t>(packed[dst])==std::bit_cast<std::uint32_t>(values[src]) &&
                        std::bit_cast<std::uint32_t>(refreshed[dst])==std::bit_cast<std::uint32_t>(changed[src]),
                        "sliced CSR entry order or bit pattern");
                }
            }
            slots+=std::size_t(longest)*width;
        }
        require(data.columns().size()==slots && data.packed_slots()==slots && data.nnz()==values.size(),"sliced CSR padded extent");
    }
    const std::uint32_t invalid_offsets[]{0,1}, invalid_columns[]{7};
    bool rejected=false;
    try { (void)gpu::sliced_csr_topology(1,7,invalid_offsets,invalid_columns); }
    catch (const std::invalid_argument&) { rejected=true; }
    require(rejected,"sliced CSR accepted invalid topology");
}

int main() {
    try {
        require(multiply_wide(~std::uint64_t{0},~std::uint64_t{0}) ==
                limbs128{1,0,0,0,65534,65535,65535,65535},"wide product");
        fixed_conversion();
        band_conversion();
        std::mt19937_64 rng(42);
        native_products<float,std::uint32_t>(format::fp32,rng);
        native_products<double,std::uint64_t>(format::fp64,rng);
        for (auto f : {format::fp16,format::bf16,format::fp32,format::fp64,format::fp80}) {
            const auto t = traits(f);
            const auto bias = static_cast<std::uint16_t>(t.bias());
            const auto all = static_cast<std::uint16_t>(t.max_exponent_field());
            const auto h = t.hidden_bit();
            const binary one{false,bias,0}, half{false,static_cast<std::uint16_t>(bias-1),0};
            const binary two{false,static_cast<std::uint16_t>(bias+1),0};
            const binary minsub{false,0,1}, maxsub{false,0,h-1};
            const binary minnormal{false,1,0}, maxfinite{false,static_cast<std::uint16_t>(all-1),h-1};
            require(multiply(f,one,one).value == one,"identity");
            require(add(f,one,one).value == two,"addition");
            require(subtract(f,one,one).value == binary{},"cancellation");
            require(add(f,minsub,maxsub).value == minnormal,"subnormal addition");
            require(subtract(f,minnormal,minsub).value == maxsub,"subnormal difference");
            require(add(f,one,minsub).value == one && add(f,one,minsub).flags.inexact,"wide alignment");
            require(subtract(f,one,minsub).value == one && subtract(f,one,minsub).flags.inexact,"wide subtraction");
            const auto fused = mathurgy::fma(f,maxfinite,two,binary{true,maxfinite.exponent,maxfinite.fraction});
            require(fused.value == maxfinite && !fused.flags.overflow && !fused.flags.inexact,"fused overflow cancellation");
            const binary above_one{false,bias,1};
            const binary below_one{false,static_cast<std::uint16_t>(bias-1),h-1};
            const auto residual = mathurgy::fma(f,above_one,below_one,binary{true,bias,0});
            require(residual.value != binary{},"fused cancellation retains residual");
            for (auto g : {format::fp16,format::bf16,format::fp32,format::fp64,format::fp80}) {
                const auto gt = traits(g);
                require(convert(f,g,one).value == binary{false,static_cast<std::uint16_t>(gt.bias()),0},"conversion identity");
                if (gt.precision >= t.precision && gt.exponent_bits >= t.exponent_bits) {
                    const auto widened = convert(f,g,minsub);
                    require(!widened.flags.inexact && convert(g,f,widened.value).value == minsub,"exact widening");
                }
            }
            require(multiply(f,minsub,one).value == minsub,"subnormal identity");
            const auto tie = multiply(f,minsub,half);
            require(tie.value == binary{} && tie.flags.underflow && tie.flags.inexact,"subnormal tie");
            const auto up = multiply(f,binary{false,0,3},half);
            require(up.value == binary{false,0,2} && up.flags.underflow,"odd subnormal tie");
            const auto boundary = multiply(f,minnormal,binary{false,static_cast<std::uint16_t>(bias-1),h-1});
            require(boundary.value == minnormal && boundary.flags.inexact && !boundary.flags.underflow,"normal rounding boundary");
            require(multiply(f,maxsub,one).value == maxsub,"max subnormal");
            const auto over = multiply(f,maxfinite,two);
            require(over.value == binary{false,all,0} && over.flags.overflow && over.flags.inexact,"overflow");
            require(multiply(f,binary{true,0,0},two).value == binary{true,0,0},"signed zero");
            require(multiply(f,binary{false,all,0},binary{}).flags.invalid,"infinity times zero");
            require(multiply(f,binary{false,all,1},one).flags.invalid,"signaling NaN");
            const auto square = multiply(f,binary{false,bias,h-1},binary{false,bias,h-1});
            require(square.value == binary{false,static_cast<std::uint16_t>(bias+1),h-2},"wide significand rounding");
        }
        sliced_csr_layout();
        require(!aie::target(aie::architecture::aie2).block_float_matrix &&
                 aie::target(aie::architecture::aie2p).block_float_matrix,"architecture selection");
        std::cout << "Numerical qualification passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

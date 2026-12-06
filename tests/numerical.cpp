#include <mathurgy/core/binary.hpp>
#include <mathurgy/core/wide.hpp>
#include <mathurgy/aie/target.hpp>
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

int main() {
    try {
        require(multiply_wide(~std::uint64_t{0},~std::uint64_t{0}) ==
                limbs128{1,0,0,0,65534,65535,65535,65535},"wide product");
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
        require(!aie::target(aie::architecture::aie2).block_float_matrix &&
                 aie::target(aie::architecture::aie2p).block_float_matrix,"architecture selection");
        std::cout << "Numerical qualification passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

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
        const Float x = std::bit_cast<Float>(a);
        const Float y = std::bit_cast<Float>(b);
        volatile Float ref = x*y;
        if (std::isnan(ref)) continue;
        const auto expected = decode(f,std::bit_cast<UInt>(static_cast<Float>(ref)));
        require(multiply(f,decode(f,a),decode(f,b)).value == expected,"native product mismatch");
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

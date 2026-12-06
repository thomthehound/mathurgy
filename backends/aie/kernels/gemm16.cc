#include <aie_api/aie.hpp>
#include <stdint.h>

extern "C" void mathurgy_gemm16(const int16_t* __restrict input,
                                int32_t* __restrict output) {
#if __AIE_ARCH__ != 20 && __AIE_ARCH__ != 21
#error Unsupported AIE architecture
#endif
    constexpr unsigned steps = 64;
    const auto* a = input;
    const auto* b = input + steps*16;
    using matrix = aie::mmul<4,4,8,int16_t,int16_t,acc64>;
    aie::set_rounding(aie::rounding_mode::floor);
    aie::set_saturation(aie::saturation_mode::none);
    matrix accum;
    accum.mul(aie::load_v<16>(a),aie::load_v<32>(b));
    for (unsigned k = 1; k < steps; ++k)
        accum.mac(aie::load_v<16>(a+16*k),aie::load_v<32>(b+32*k));
    aie::store_v(output,accum.to_vector<int32_t>(0));
    aie::store_v(output+32,accum.to_vector<int32_t>(32));
}

#include <aie_api/aie.hpp>
#include <stdint.h>

extern "C" void mathurgy_residue_gemm(const int8_t* __restrict input,
                                       int32_t* __restrict output) {
    constexpr unsigned steps = 32;
    const int8_t* a = input;
    const int8_t* b = input + steps*64;
#if __AIE_ARCH__ == 21
    using matrix = aie::mmul<8,8,8,int8_t,int8_t>;
    matrix accum;
    accum.mul(aie::load_v<64>(a),aie::load_v<64>(b));
    for (unsigned k = 1; k < steps; ++k)
        accum.mac(aie::load_v<64>(a+64*k),aie::load_v<64>(b+64*k));
    aie::store_v(output,accum.to_vector<int32_t>());
#elif __AIE_ARCH__ == 20
    using matrix = aie::mmul<4,8,8,int8_t,int8_t>;
    matrix upper, lower;
    auto rhs = aie::load_v<64>(b);
    upper.mul(aie::load_v<32>(a),rhs);
    lower.mul(aie::load_v<32>(a+32),rhs);
    for (unsigned k = 1; k < steps; ++k) {
        rhs = aie::load_v<64>(b+64*k);
        upper.mac(aie::load_v<32>(a+64*k),rhs);
        lower.mac(aie::load_v<32>(a+64*k+32),rhs);
    }
    aie::store_v(output,upper.to_vector<int32_t>());
    aie::store_v(output+32,lower.to_vector<int32_t>());
#else
#error Unsupported AIE architecture
#endif
}

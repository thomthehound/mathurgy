#include <aie_api/aie.hpp>
#include <stdint.h>

extern "C" void mathurgy_copy(const int16_t* __restrict input,
                              int16_t* __restrict output) {
#if __AIE_ARCH__ == 21
    constexpr unsigned lanes = 32;
#elif __AIE_ARCH__ == 20
    constexpr unsigned lanes = 16;
#else
#error Unsupported AIE architecture
#endif
    for (unsigned i = 0; i < 2048; i += lanes)
        aie::store_v(output+i,aie::load_v<lanes>(input+i));
}

extern "C" void mathurgy_mul16(const int16_t* __restrict input,
                               int32_t* __restrict output) {
#if __AIE_ARCH__ == 21
    constexpr unsigned lanes = 32;
#elif __AIE_ARCH__ == 20
    constexpr unsigned lanes = 16;
#else
#error Unsupported AIE architecture
#endif
    for (unsigned i = 0; i < 1024; i += lanes) {
        auto a = aie::load_v<lanes>(input+i);
        auto b = aie::load_v<lanes>(input+1024+i);
        auto product = aie::mul<acc32>(a,b);
        aie::store_v(output+i,product.to_vector<int32_t>(0));
    }
}

#include <mathurgy/core/binary.hpp>
#include <iostream>

int main() {
    using namespace mathurgy;
    // 1.5 * 2 + 0.5 = 3.5, independently of the host floating-point ABI.
    const auto result = fma(format::fp32, {false, 127, 0x400000},
                            {false, 128, 0}, {false, 126, 0});
    const auto narrowed = convert(format::fp32, format::fp16, result.value);
    if (result.value != binary{false, 128, 0x600000} ||
        narrowed.value != binary{false, 16, 0x300} ||
        result.flags.inexact || narrowed.flags.inexact)
        return 1;
    std::cout << "Installed numerical core: exact FMA and conversion passed\n";
}

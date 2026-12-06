#pragma once
namespace mathurgy::aie {
enum class architecture { aie2, aie2p };
struct capabilities {
    bool block_float_matrix;
};
constexpr capabilities target(architecture arch) {
    switch (arch) {
    case architecture::aie2: return {false};
    case architecture::aie2p: return {true};
    }
    throw "invalid AIE architecture";
}
}

#pragma once
#include <mathurgy/gpu/runtime.hpp>
#include <string_view>
#include <stdexcept>

namespace mathurgy::gpu {

enum class kernel {
#define MATHURGY_KERNEL(name, reads, writes, dxil, spirv, subgroup, words, family) name,
#include <mathurgy/gpu/kernels.def>
#undef MATHURGY_KERNEL
};

enum class kernel_family { common, matrix, dxil, subgroup };

struct kernel_specification {
    std::string_view name;
    bindings layout;
    unsigned dxil_tile, spirv_tile, subgroup_size;
    kernel_family family;
};

constexpr kernel_specification specification(kernel id) {
    switch (id) {
#define MATHURGY_KERNEL(name, reads, writes, dxil, spirv, subgroup, words, family) \
    case kernel::name: return {#name, {reads, writes, words}, dxil, spirv, subgroup, kernel_family::family};
#include <mathurgy/gpu/kernels.def>
#undef MATHURGY_KERNEL
    }
    throw std::invalid_argument("unknown numerical kernel");
}
}

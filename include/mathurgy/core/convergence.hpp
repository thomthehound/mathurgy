#pragma once
#include <cstdint>

namespace mathurgy {

// Convergence refers to the solver's recursive residual, not a separately
// recomputed residual or a bound on forward solution error.
enum class iteration_status : std::uint32_t { running, residual_converged, breakdown };

struct iteration_state {
    iteration_status status;
    std::uint32_t iterations;
    float residual_squared;
    float coefficient; // Current recurrence coefficient.
};
static_assert(sizeof(iteration_state) == 16);
}

[[vk::binding(0, 0)]] StructuredBuffer<float> scalar_value : register(t0);
#ifdef MATHURGY_PRECONDITIONED
[[vk::binding(1, 0)]] StructuredBuffer<float> rho_value : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> state : register(u0);
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> row_args : register(u1);
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> tile_args : register(u2);
#else
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> state : register(u0);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> row_args : register(u1);
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> tile_args : register(u2);
#endif
[[vk::push_constant]] cbuffer Parameters
{
    uint phase;
    float tolerance_squared;
    uint matvec_groups, tiles;
};

#include "cg_recurrence.slangh"

#ifdef MATHURGY_PRECONDITIONED
typealias Partial = float2;
#else
typealias Partial = float;
#endif
typealias ReductionValue = Partial;
#include "row_reduce.slangh"

Partial load_partial(uint i)
{
#ifdef MATHURGY_PRECONDITIONED
    return float2(scalar_value[i], phase == 1 ? 0.0f : rho_value[i]);
#else
    return scalar_value[i];
#endif
}

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 lane : SV_GroupThreadID)
{
    if (tiles == 1 && lane.x != 0) return;
    if (phase != 0 && state[0] != 0)
    {
        // A fused curvature producer can disable the update packet but
        // cannot modify the indirect packet that launched it.
        if (phase == 2 && lane.x == 0 && state[0] == 2)
            row_args[0] = 0;
        return;
    }
    Partial sum = Partial(0);
    // The solver has at most 256 tiles. The final reduction is the same
    // tree as reduce_fp32, but its result is consumed in this workgroup.
    if (tiles == 1)
    {
        sum = load_partial(0);
    }
    else
    {
        for (uint i = lane.x; i < tiles; i += 128)
            sum += load_partial(i);
        sum = row_reduce(sum, lane.x, 128);
        if (lane.x != 0) return;
    }
#ifdef MATHURGY_PRECONDITIONED
    advance(sum.x, sum.y, phase, tolerance_squared);
#else
    advance(sum, 0.0f, phase, tolerance_squared);
#endif
    // Initialize full grids; terminal transitions disable every numerical pass.
    if (phase == 0 || state[0] != 0)
    {
        bool running = state[0] == 0;
        row_args[0] = running ? matvec_groups : 0;
        tile_args[0] = running ? tiles : 0;
        row_args[1] = row_args[2] = 1;
        tile_args[1] = tile_args[2] = 1;
    }
}

#ifdef MATHURGY_CG_INIT
[[vk::binding(0, 0)]] StructuredBuffer<float> rhs : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float> product : register(t1);
#ifdef MATHURGY_PRECONDITIONED
[[vk::binding(2, 0)]] StructuredBuffer<float> inverse_diagonal : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<float> direction : register(u0);
[[vk::binding(4, 0)]] RWStructuredBuffer<float> residual : register(u1);
[[vk::binding(5, 0)]] RWStructuredBuffer<float> residual_partials : register(u2);
[[vk::binding(6, 0)]] RWStructuredBuffer<float> rho_partials : register(u3);
#else
[[vk::binding(2, 0)]] RWStructuredBuffer<float> direction : register(u0);
[[vk::binding(3, 0)]] RWStructuredBuffer<float> residual : register(u1);
[[vk::binding(4, 0)]] RWStructuredBuffer<float> residual_partials : register(u2);
#endif
#else
[[vk::binding(0, 0)]] StructuredBuffer<float> direction : register(t0);
#ifdef MATHURGY_PRECONDITIONED
[[vk::binding(1, 0)]] StructuredBuffer<float> inverse_diagonal : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<uint> state : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<float> solution : register(u0);
[[vk::binding(4, 0)]] RWStructuredBuffer<float> residual : register(u1);
[[vk::binding(5, 0)]] RWStructuredBuffer<float> product : register(u2);
[[vk::binding(6, 0)]] RWStructuredBuffer<float> residual_partials : register(u3);
[[vk::binding(7, 0)]] RWStructuredBuffer<float> rho_partials : register(u4);
#else
[[vk::binding(1, 0)]] StructuredBuffer<float> product : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<uint> state : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<float> solution : register(u0);
[[vk::binding(4, 0)]] RWStructuredBuffer<float> residual : register(u1);
[[vk::binding(5, 0)]] RWStructuredBuffer<float> residual_partials : register(u2);
#endif
#endif
#ifdef MATHURGY_PRECONDITIONED
typealias Partial = float2;
#else
typealias Partial = float;
#endif
[[vk::push_constant]] cbuffer Parameters
{
    uint count, padding0, padding1, padding2;
};

typealias ReductionValue = Partial;
#include "row_reduce.slangh"
#include "cg_update_tile.slangh"

// Preserve the 256-element dot tile and 128-lane reduction tree.
[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
#ifdef MATHURGY_CG_INIT
    float alpha = 0.0f;
#else
    float alpha = asfloat(state[3]);
#endif
    Partial sum = update_tile(group.x,lane.x,alpha);
    sum = row_reduce(sum, lane.x, 128);
    if (lane.x == 0)
    {
#ifdef MATHURGY_PRECONDITIONED
        residual_partials[group.x] = sum.x;
        rho_partials[group.x] = sum.y;
#else
        residual_partials[group.x] = sum;
#endif
    }
}

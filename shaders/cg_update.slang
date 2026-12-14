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

groupshared Partial partial[128];

// Preserve the 256-element dot tile and 128-lane reduction tree.
// A*p is dead after the residual update; its slot becomes z for PCG.
[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
#ifndef MATHURGY_CG_INIT
    float alpha = asfloat(state[3]);
#endif
    Partial sum = Partial(0);
    for (uint i = group.x * 256 + lane.x; i < min(group.x * 256 + 256, count); i += 128)
    {
#ifdef MATHURGY_CG_INIT
        float r = rhs[i] - product[i];
#else
        solution[i] += alpha * direction[i];
        float r = residual[i] - alpha * product[i];
#endif
        residual[i] = r;
#ifdef MATHURGY_PRECONDITIONED
        float z = inverse_diagonal[i] * r;
#ifdef MATHURGY_CG_INIT
        direction[i] = z;
#else
        product[i] = z;
#endif
        sum += float2(r*r, r*z);
#else
#ifdef MATHURGY_CG_INIT
        direction[i] = r;
#endif
        sum += r*r;
#endif
    }
    partial[lane.x] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 64; stride > 0; stride >>= 1)
    {
        if (lane.x < stride) partial[lane.x] += partial[lane.x + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane.x == 0)
    {
#ifdef MATHURGY_PRECONDITIONED
        residual_partials[group.x] = partial[0].x;
        rho_partials[group.x] = partial[0].y;
#else
        residual_partials[group.x] = partial[0];
#endif
    }
}

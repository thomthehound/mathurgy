[[vk::binding(0, 0)]] StructuredBuffer<uint> offsets : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> columns : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<float> coefficients : register(t2);
[[vk::binding(3, 0)]] StructuredBuffer<float> vector_values : register(t3);
[[vk::binding(4, 0)]] StructuredBuffer<float> rhs : register(t4);
#ifdef MATHURGY_RESIDUAL_ONLY
[[vk::binding(5, 0)]] RWStructuredBuffer<float> residual_partials : register(u0);
#else
#ifdef MATHURGY_PRECONDITIONED
[[vk::binding(5, 0)]] StructuredBuffer<float> inverse_diagonal : register(t5);
[[vk::binding(6, 0)]] RWStructuredBuffer<float> direction : register(u0);
[[vk::binding(7, 0)]] RWStructuredBuffer<float> residual : register(u1);
[[vk::binding(8, 0)]] RWStructuredBuffer<float> residual_partials : register(u2);
[[vk::binding(9, 0)]] RWStructuredBuffer<float> rho_partials : register(u3);
#else
[[vk::binding(5, 0)]] RWStructuredBuffer<float> direction : register(u0);
[[vk::binding(6, 0)]] RWStructuredBuffer<float> residual : register(u1);
[[vk::binding(7, 0)]] RWStructuredBuffer<float> residual_partials : register(u2);
#endif
#endif
[[vk::push_constant]] cbuffer Parameters
{
    uint count, padding0, padding1, padding2;
};
#ifdef MATHURGY_PRECONDITIONED
typealias Partial = float2;
#else
typealias Partial = float;
#endif
typealias ReductionValue = Partial;
#include "row_reduce.slangh"
#include "csr_row_dot.slangh"
#ifndef MATHURGY_RESIDUAL_ONLY
#include "cg_initialize_residual.slangh"
#endif

// Match the scalar CSR producer and the 256-element residual reduction tile
// without materializing the matrix-vector product.
[shader("compute")]
[numthreads(128,1,1)]
void main(uint3 group : SV_GroupID,uint3 lane : SV_GroupThreadID)
{
    Partial sum = Partial(0);
    for (uint i=group.x*256+lane.x; i<min(group.x*256+256,count); i+=128)
    {
        float r = rhs[i]-row_dot(i,0,1);
#ifdef MATHURGY_RESIDUAL_ONLY
        sum += r*r;
#else
        sum += initialize_residual(i,r);
#endif
    }
    sum = row_reduce(sum,lane.x,128);
    if (lane.x==0)
    {
#ifdef MATHURGY_PRECONDITIONED
        residual_partials[group.x]=sum.x;
        rho_partials[group.x]=sum.y;
#else
        residual_partials[group.x]=sum;
#endif
    }
}

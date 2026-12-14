[[vk::binding(0, 0)]] StructuredBuffer<uint> offsets : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> columns : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<float> coefficients : register(t2);
[[vk::binding(3, 0)]] StructuredBuffer<float> rhs : register(t3);
#ifdef MATHURGY_PRECONDITIONED
[[vk::binding(4, 0)]] StructuredBuffer<float> inverse_diagonal : register(t4);
[[vk::binding(5, 0)]] RWStructuredBuffer<float> solution : register(u0);
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> result : register(u1);
groupshared uint state[5];
typealias Partial = float2;
#else
[[vk::binding(4, 0)]] RWStructuredBuffer<float> solution : register(u0);
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> result : register(u1);
groupshared uint state[4];
typealias Partial = float;
#endif
[[vk::push_constant]] cbuffer Parameters
{
    uint rows, budget;
    float tolerance_squared;
    uint entries;
};

groupshared float direction[256];
typealias ReductionValue = Partial;
#include "row_reduce.slangh"
#include "cg_recurrence.slangh"

float row_dot(uint row, uint matrix_base)
{
    float sum = 0.0f;
    for (uint i=offsets[row]; i<offsets[row+1]; ++i)
        sum += coefficients[matrix_base+i]*direction[columns[i]];
    return sum;
}

// All 128 lanes participate; the leader consumes the same reduction tree
// as the scalar CSR multipass solver and publishes the next recurrence state.
void reduce_and_advance(Partial value, uint lane, uint phase)
{
    value = row_reduce(value,lane,128);
    if (lane == 0)
    {
#ifdef MATHURGY_PRECONDITIONED
        advance(value.x,value.y,phase,tolerance_squared);
#else
        advance(value,0.0f,phase,tolerance_squared);
#endif
    }
    GroupMemoryBarrierWithGroupSync();
}

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 lane : SV_GroupThreadID, uint3 group : SV_GroupID)
{
    uint vector_base=group.x*rows, matrix_base=group.x*entries;
    float x[2], residual[2], z[2];
#ifdef MATHURGY_PRECONDITIONED
    float inverse[2];
#endif
    [unroll]
    for (uint j=0; j<2; ++j)
    {
        uint row = lane.x+128*j;
        x[j] = 0.0f;
#ifdef MATHURGY_PRECONDITIONED
        inverse[j] = 0.0f;
#endif
        if (row < rows)
        {
            x[j] = solution[vector_base+row];
#ifdef MATHURGY_PRECONDITIONED
            inverse[j] = inverse_diagonal[vector_base+row];
#endif
        }
        direction[row] = x[j];
    }
    GroupMemoryBarrierWithGroupSync();

    Partial sum = Partial(0);
    [unroll]
    for (uint j=0; j<2; ++j)
    {
        uint row = lane.x+128*j;
        residual[j] = 0.0f;
        if (row < rows) residual[j] = rhs[vector_base+row]-row_dot(row,matrix_base);
#ifdef MATHURGY_PRECONDITIONED
        z[j] = inverse[j]*residual[j];
        sum += float2(residual[j]*residual[j],residual[j]*z[j]);
#else
        z[j] = residual[j];
        sum += residual[j]*residual[j];
#endif
    }
    reduce_and_advance(sum,lane.x,0);
    [unroll]
    for (uint j=0; j<2; ++j)
        direction[lane.x+128*j] = z[j];
    GroupMemoryBarrierWithGroupSync();

    for (uint step=0; step<budget && state[0]==0; ++step)
    {
        float product[2], p[2];
        sum = Partial(0);
        [unroll]
        for (uint j=0; j<2; ++j)
        {
            uint row = lane.x+128*j;
            p[j] = direction[row];
            product[j] = 0.0f;
            if (row < rows) product[j] = row_dot(row,matrix_base);
#ifdef MATHURGY_PRECONDITIONED
            sum += float2(p[j]*product[j],0.0f);
#else
            sum += p[j]*product[j];
#endif
        }
        reduce_and_advance(sum,lane.x,1);
        if (state[0]!=0) break;

        float alpha = asfloat(state[3]);
        sum = Partial(0);
        [unroll]
        for (uint j=0; j<2; ++j)
        {
            x[j] += alpha*p[j];
            residual[j] -= alpha*product[j];
#ifdef MATHURGY_PRECONDITIONED
            z[j] = inverse[j]*residual[j];
            sum += float2(residual[j]*residual[j],residual[j]*z[j]);
#else
            z[j] = residual[j];
            sum += residual[j]*residual[j];
#endif
        }
        reduce_and_advance(sum,lane.x,2);
        if (state[0]!=0) break;

        float beta = asfloat(state[3]);
        [unroll]
        for (uint j=0; j<2; ++j)
            direction[lane.x+128*j] = z[j]+beta*p[j];
        GroupMemoryBarrierWithGroupSync();
    }

    [unroll]
    for (uint j=0; j<2; ++j)
    {
        uint row = lane.x+128*j;
        if (row < rows) solution[vector_base+row] = x[j];
    }
    if (lane.x==0)
    {
        [unroll]
        for (uint i=0; i<4; ++i) result[group.x*4+i] = state[i];
    }
}

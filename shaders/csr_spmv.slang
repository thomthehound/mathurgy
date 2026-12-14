[[vk::binding(0, 0)]] StructuredBuffer<uint> offsets : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> columns : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<float> coefficients : register(t2);
[[vk::binding(3, 0)]] StructuredBuffer<float> vector_values : register(t3);
[[vk::binding(4, 0)]] RWStructuredBuffer<float> output_values : register(u0);
#ifdef MATHURGY_CG_SCALAR
[[vk::binding(5, 0)]] RWStructuredBuffer<float> dot_partials : register(u1);
#endif
[[vk::push_constant]] cbuffer Dimensions
{
    uint rows, row_shift, compute_dot, padding;
};

typealias ReductionValue = float;
#include "row_reduce.slangh"

#ifdef MATHURGY_CSR_ADAPTIVE
groupshared uint long_count;
groupshared uint long_rows[128];
#endif

float row_dot(uint row, uint local, uint width)
{
    float sum = 0.0f;
    uint first = offsets[row], last = offsets[row + 1];
    for (uint i = first + local; i < last; i += width)
        sum += coefficients[i] * vector_values[columns[i]];
    return sum;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
#ifdef MATHURGY_CG_SCALAR
    // Keep the 256-element dot tile: each lane computes two complete rows
    // and consumes their products without reloading A*x.
    float sum = 0.0f;
    for (uint row = group.x * 256 + lane.x; row < min(group.x * 256 + 256, rows); row += 128)
    {
        float value = row_dot(row, 0, 1);
        output_values[row] = value;
        if (compute_dot != 0) sum += vector_values[row] * value;
    }
    if (compute_dot != 0)
    {
        sum = row_reduce(sum, lane.x, 128);
        if (lane.x == 0) dot_partials[group.x] = sum;
    }
#elif defined(MATHURGY_CSR_ADAPTIVE)
    // Short rows stay scalar; outliers share the group without a global
    // row permutation or a second output pass.
    if (lane.x == 0) long_count = 0;
    GroupMemoryBarrierWithGroupSync();
    uint row = group.x * 128 + lane.x;
    if (row < rows)
    {
        if (offsets[row+1] - offsets[row] <= 16)
            output_values[row] = row_dot(row, 0, 1);
        else
        {
            uint slot;
            InterlockedAdd(long_count, 1u, slot);
            long_rows[slot] = row;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // A single outlier owns the full group; clustered outliers share
    // independent reduction rows. All lanes follow the same batch schedule.
    uint count = long_count;
    uint lanes = count <= 1 ? 128u : count <= 4 ? 32u : 8u;
    uint local = lane.x & (lanes-1);
    uint slot = lane.x / lanes;
    uint batch = 128u / lanes;
    for (uint i = 0; i < count; i += batch)
    {
        bool valid = i+slot < count;
        uint long_row = valid ? long_rows[i+slot] : 0;
        float sum = valid ? row_dot(long_row,local,lanes) : 0.0f;
        sum = row_reduce(sum,lane.x,lanes);
        if (valid && local == 0) output_values[long_row] = sum;
        if (i+batch < count) GroupMemoryBarrierWithGroupSync();
    }
#else
    uint row_lanes = 1u << row_shift;
    uint row = group.x * (128u >> row_shift) + (lane.x >> row_shift);
    uint local = lane.x & (row_lanes - 1);
    float sum = 0.0f;
    if (row < rows) sum = row_dot(row, local, row_lanes);
    sum = row_reduce(sum, lane.x, row_lanes);
    if (local == 0 && row < rows) output_values[row] = sum;
#endif
}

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

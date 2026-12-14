[[vk::binding(0, 0)]] StructuredBuffer<uint> offsets : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> columns : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<float> coefficients : register(t2);
[[vk::binding(3, 0)]] StructuredBuffer<float> vector_values : register(t3);
[[vk::binding(4, 0)]] RWStructuredBuffer<float> output_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint rows, row_shift, padding1, padding2;
};

typealias ReductionValue = float;
#include "row_reduce.slangh"

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint row_lanes = 1u << row_shift;
    uint row = group.x * (128u >> row_shift) + (lane.x >> row_shift);
    uint local = lane.x & (row_lanes - 1);
    float sum = 0.0f;
    if (row < rows)
    {
        uint first = offsets[row], last = offsets[row + 1];
        for (uint i = first + local; i < last; i += row_lanes)
            sum += coefficients[i] * vector_values[columns[i]];
    }
    sum = row_reduce(sum, lane.x, row_lanes);
    if (local == 0 && row < rows) output_values[row] = sum;
}

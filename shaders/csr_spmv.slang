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
groupshared uint long_counts[4];
groupshared uint long_rows[128];
#endif

#include "csr_row_dot.slangh"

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
    if (lane.x < 4) long_counts[lane.x] = 0;
    GroupMemoryBarrierWithGroupSync();
    uint row = group.x * 128 + lane.x;
    if (row < rows)
    {
        uint first = offsets[row], last = offsets[row+1];
        if (last-first <= 16)
            output_values[row] = row_dot_range(first,last,0,1);
        else
        {
            // Each 32-row range has an independent counter and list.
            uint bucket = lane.x >> 5, slot;
            InterlockedAdd(long_counts[bucket],1u,slot);
            long_rows[bucket*32+slot] = row;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // A single outlier owns the full group; clustered outliers share
    // independent reduction rows. All lanes follow the same batch schedule.
    uint end0 = long_counts[0];
    uint end1 = end0+long_counts[1];
    uint end2 = end1+long_counts[2];
    uint count = end2+long_counts[3];
    uint lanes = count <= 1 ? 128u : count <= 4 ? 32u : 8u;
    uint local = lane.x & (lanes-1);
    uint slot = lane.x / lanes;
    uint batch = 128u / lanes;
    for (uint i = 0; i < count; i += batch)
    {
        uint rank = i+slot;
        bool valid = rank < count;
        uint long_row = 0;
        if (valid)
        {
            // With a full long-row population, the dense row order is
            // already the schedule; the local lists need not be read.
            if (count == 128)
                long_row = group.x*128+rank;
            else if (rank < end0) long_row = long_rows[rank];
            else if (rank < end1) long_row = long_rows[32+rank-end0];
            else if (rank < end2) long_row = long_rows[64+rank-end1];
            else long_row = long_rows[96+rank-end2];
        }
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

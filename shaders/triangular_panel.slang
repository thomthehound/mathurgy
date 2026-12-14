[[vk::binding(0, 0)]] StructuredBuffer<float> factor : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> status : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float> rhs : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint n, columns, factor_pitch, rhs_pitch;
    uint first, width, transposed, forward;
};

float coefficient(uint row, uint col)
{
    return factor[transposed != 0 ? col*factor_pitch+row : row*factor_pitch+col];
}

#if defined(MATHURGY_TRIANGULAR_NARROW) && defined(MATHURGY_TRIANGULAR_UPDATE)
typealias ReductionValue = float;
#include "row_reduce.slangh"

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    if (status[0] != 0xffffffffu) return;
    uint row = (forward != 0 ? first+width : 0u) + group.y*16 + (lane.x >> 3);
    uint limit = forward != 0 ? n : first;
    uint local = lane.x & 7u;
    uint col = group.x;
    float sum = 0.0f;
    if (row < limit)
        for (uint j = local; j < width; j += 8)
            sum += coefficient(row,first+j) * rhs[(first+j)*rhs_pitch+col];
    sum = row_reduce(sum, lane.x, 8);
    if (local == 0 && row < limit)
        rhs[row*rhs_pitch+col] -= sum;
}

#elif defined(MATHURGY_TRIANGULAR_NARROW)
groupshared float panel[64][65];
groupshared float pivots[64];

// Index the panel in substitution order, including backward solves.
uint ordered_row(uint i)
{
    return first + (forward != 0 ? i : width-1-i);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    if (status[0] != 0xffffffffu) return;
    uint i = lane.x, col = group.x;
    float value = 0.0f;
    if (i < width)
    {
        uint row = ordered_row(i);
        value = rhs[row*rhs_pitch+col];
        // Adjacent lanes load along the physically contiguous factor axis.
        if (transposed != 0)
            for (uint j = 0; j <= i; ++j)
                panel[i][j] = coefficient(row,ordered_row(j));
        else
            for (uint j = 0; j < width; ++j)
                if (j >= i) panel[j][i] = coefficient(ordered_row(j),row);
    }
    GroupMemoryBarrierWithGroupSync();
    // Each pivot has its own slot, so the next pivot cannot overwrite a
    // value still being consumed by another lane.
    for (uint j = 0; j < width; ++j)
    {
        if (i == j)
        {
            value /= panel[j][j];
            pivots[j] = value;
        }
        GroupMemoryBarrierWithGroupSync();
        if (i > j && i < width)
            value -= panel[i][j] * pivots[j];
    }
    if (i < width) rhs[ordered_row(i)*rhs_pitch+col] = value;
}

#elif defined(MATHURGY_TRIANGULAR_UPDATE)
groupshared float left_tile[16][16];
groupshared float right_tile[16][16];

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 lane : SV_GroupThreadID)
{
    if (status[0] != 0xffffffffu) return;
    uint row = (forward != 0 ? first+width : 0u) + id.y;
    uint limit = forward != 0 ? n : first;
    uint col = id.x;
    left_tile[lane.y][lane.x] = row < limit && lane.x < width ?
        coefficient(row,first+lane.x) : 0.0f;
    right_tile[lane.y][lane.x] = col < columns && lane.y < width ?
        rhs[(first+lane.y)*rhs_pitch+col] : 0.0f;
    GroupMemoryBarrierWithGroupSync();
    if (row >= limit || col >= columns) return;
    float sum = 0;
    [unroll]
    for (uint j = 0; j < 16; ++j)
        sum += left_tile[lane.y][j] * right_tile[j][lane.x];
    rhs[row*rhs_pitch+col] -= sum;
}
#else
float panel_value(uint col, uint j)
{
    return j < width ? rhs[(first+j)*rhs_pitch+col] : 0.0f;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint col = id.x;
    if (col >= columns || status[0] != 0xffffffffu) return;
    float solved[16] = {
        panel_value(col, 0), panel_value(col, 1), panel_value(col, 2), panel_value(col, 3),
        panel_value(col, 4), panel_value(col, 5), panel_value(col, 6), panel_value(col, 7),
        panel_value(col, 8), panel_value(col, 9), panel_value(col, 10), panel_value(col, 11),
        panel_value(col, 12), panel_value(col, 13), panel_value(col, 14), panel_value(col, 15)
    };
    for (uint t = 0; t < width; ++t)
    {
        uint k = forward != 0 ? t : width-1-t;
        float value = solved[k];
        for (uint j = 0; j < t; ++j)
        {
            uint prior = forward != 0 ? j : width-1-j;
            value -= coefficient(first+k,first+prior) * solved[prior];
        }
        solved[k] = value / coefficient(first+k,first+k);
    }
    for (uint k = 0; k < width; ++k)
        rhs[(first+k)*rhs_pitch+col] = solved[k];
}
#endif

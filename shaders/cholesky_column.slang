[[vk::binding(0, 0)]] StructuredBuffer<uint> status : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<float> matrix_values : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint n, pitch, first, width;
};

// Cooperative contiguous loads stage the panel column and the common
// triangular factor. Each lane then owns one independent row solve.
groupshared float rhs_tile[64][17];
groupshared float factor_tile[16][17];

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    if (status[0] != 0xffffffffu) return;
    uint base = first + width + group.x*64;
    uint col = lane.x & 15u;
    uint local = lane.x >> 4;
    [unroll]
    for (uint i = 0; i < 4; ++i)
    {
        uint r = local + 4*i;
        if (r < width && col <= r)
            factor_tile[r][col] = matrix_values[(first+r)*pitch + first+col];
    }
    [unroll]
    for (uint i = 0; i < 16; ++i)
    {
        uint r = local + 4*i;
        rhs_tile[r][col] = base+r < n && col < width ?
            matrix_values[(base+r)*pitch + first+col] : 0.0f;
    }
    GroupMemoryBarrierWithGroupSync();

    if (base+lane.x < n)
    {
        float solved[16];
        [unroll]
        for (uint k = 0; k < 16; ++k)
            solved[k] = rhs_tile[lane.x][k];
        [unroll]
        for (uint k = 0; k < 16; ++k)
        {
            if (k < width)
            {
                float value = solved[k];
                [unroll]
                for (uint j = 0; j < k; ++j)
                    value -= solved[j] * factor_tile[k][j];
                solved[k] = value / factor_tile[k][k];
            }
        }
        [unroll]
        for (uint k = 0; k < 16; ++k)
            rhs_tile[lane.x][k] = solved[k];
    }
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint i = 0; i < 16; ++i)
    {
        uint r = local + 4*i;
        if (base+r < n && col < width)
            matrix_values[(base+r)*pitch + first+col] = rhs_tile[r][col];
    }
}

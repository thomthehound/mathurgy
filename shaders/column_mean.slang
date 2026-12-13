[[vk::binding(0, 0)]] StructuredBuffer<float> values : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<float> result : register(u0);
[[vk::binding(2, 0)]] cbuffer Dimensions : register(b0)
{
    uint rows;
    uint cols;
    uint denominator;
    uint padding;
};

groupshared float tile[16][16];

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint col = group.x * 16 + lane.x;
    float sum = 0.0f;
#ifdef MATHURGY_MEAN_FINAL
    uint start = lane.y, end = rows;
#else
    uint start = group.y * 128 + lane.y;
    uint end = min(rows, (group.y + 1) * 128);
#endif
    if (col < cols)
        for (uint row = start; row < end; row += 16)
            sum += values[row * cols + col];
    tile[lane.y][lane.x] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint step = 8; step > 0; step >>= 1)
    {
        if (lane.y < step)
            tile[lane.y][lane.x] += tile[lane.y + step][lane.x];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane.y == 0 && col < cols)
    {
#ifdef MATHURGY_MEAN_FINAL
        result[col] = tile[0][lane.x] / float(denominator);
#else
        result[group.y * cols + col] = tile[0][lane.x];
#endif
    }
}

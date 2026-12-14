[[vk::binding(0, 0)]] StructuredBuffer<int> partial : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint2> output_bands : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint tiles, padding0, padding1, padding2;
};

uint2 add_words(uint2 a, uint2 b)
{
    uint2 s = a + b;
    s.y += uint(s.x < a.x);
    return s;
}

groupshared uint2 sums[128];

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint2 sum = uint2(0, 0);
    for (uint i = lane.x; i < tiles; i += 128)
    {
        int x = partial[group.x * tiles + i];
        sum = add_words(sum, uint2(asuint(x), x < 0 ? 0xffffffffu : 0u));
    }
    sums[lane.x] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 64; stride > 0; stride >>= 1)
    {
        if (lane.x < stride) sums[lane.x] = add_words(sums[lane.x], sums[lane.x + stride]);
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane.x == 0) output_bands[group.x] = sums[0];
}

[[vk::binding(0, 0)]] StructuredBuffer<int> partial : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint2> output_bands : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint tiles, padding0, padding1, padding2;
};

// At most 16384 tiles, each with a signed coefficient of magnitude
// below 2^26. The low and high radix-65536 sums fit independently
// in signed int32 (below 2^30 and at most 2^24 respectively).
groupshared int2 sums[128];

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    int2 sum = int2(0, 0);
    for (uint i = lane.x; i < tiles; i += 128)
    {
        int x = partial[group.x * tiles + i];
        sum += int2(int(asuint(x) & 65535u), x >> 16);
    }
    sums[lane.x] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 64; stride > 0; stride >>= 1)
    {
        if (lane.x < stride) sums[lane.x] += sums[lane.x + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane.x == 0)
    {
        int2 s = sums[0];
        uint low = asuint(s.x) + (asuint(s.y) << 16);
        output_bands[group.x] = uint2(low, asuint(s.y >> 16) + uint(low < asuint(s.x)));
    }
}

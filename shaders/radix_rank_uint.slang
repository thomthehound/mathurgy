[[vk::binding(0, 0)]] StructuredBuffer<uint> keys : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> ranks : register(u0);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> counts : register(u1);
[[vk::binding(3, 0)]] cbuffer Dimensions : register(b0)
{
    uint count, shift, tiles, padding;
};

// One bit per original position, per digit. No subgroup-width assumptions.
groupshared uint masks[128];

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint t = lane.x;
    if (t < 128) masks[t] = 0;
    GroupMemoryBarrierWithGroupSync();

    uint index = group.x * 256 + t;
    uint digit = 0;
    uint word = t >> 5, bit = t & 31u;
    if (index < count)
    {
        digit = (keys[index] >> shift) & 15u;
        InterlockedOr(masks[digit * 8 + word], 1u << bit);
    }
    GroupMemoryBarrierWithGroupSync();

    if (index < count)
    {
        uint rank = 0;
        for (uint i = 0; i < word; ++i)
            rank += countbits(masks[digit * 8 + i]);
        rank += countbits(masks[digit * 8 + word] & ((1u << bit) - 1u));
        ranks[index] = rank;
    }
    if (t < 16)
    {
        uint sum = 0;
        [unroll]
        for (uint i = 0; i < 8; ++i)
            sum += countbits(masks[t * 8 + i]);
        counts[t * tiles + group.x] = sum;
    }
}

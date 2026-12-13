[[vk::binding(0, 0)]] StructuredBuffer<uint> keys : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> partial : register(u0);
[[vk::push_constant]] cbuffer Dimensions : register(b0)
{
    uint count, bins, tiles, padding;
};

groupshared uint local_counts[256];

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    local_counts[lane.x] = 0;
    GroupMemoryBarrierWithGroupSync();

    uint first = group.x * 4096;
    uint last = min(first + 4096, count);
    for (uint i = first + lane.x; i < last; i += 256)
    {
        uint key = keys[i];
        if (key < bins) InterlockedAdd(local_counts[key], 1u);
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane.x < bins)
        partial[lane.x * tiles + group.x] = local_counts[lane.x];
}

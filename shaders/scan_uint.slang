[[vk::binding(0, 0)]] StructuredBuffer<uint> input_values : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> prefixes : register(u0);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> totals : register(u1);
[[vk::binding(3, 0)]] cbuffer Dimensions : register(b0)
{
    uint count, padding0, padding1, padding2;
};

groupshared uint tree[256];

// Work-efficient exclusive scan of 256 elements, with zero-filled partial tiles.
[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint t = lane.x;
    uint base = group.x * 256;
    uint i = base + t;
    uint j = i + 128;
    uint a = 0, b = 0;
    if (i < count) a = input_values[i];
    if (j < count) b = input_values[j];
    tree[t] = a;
    tree[t + 128] = b;
    GroupMemoryBarrierWithGroupSync();

    for (uint stride = 1; stride < 256; stride <<= 1)
    {
        uint right = (t + 1) * 2 * stride - 1;
        if (right < 256) tree[right] += tree[right - stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (t == 0)
    {
        totals[group.x] = tree[255];
        tree[255] = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 128; stride > 0; stride >>= 1)
    {
        uint right = (t + 1) * 2 * stride - 1;
        if (right < 256)
        {
            uint left = tree[right - stride];
            tree[right - stride] = tree[right];
            tree[right] += left;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (i < count) prefixes[i] = tree[t];
    if (j < count) prefixes[j] = tree[t + 128];
}

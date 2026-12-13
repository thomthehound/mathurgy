[[vk::binding(0, 0)]] StructuredBuffer<uint> input_values : register(t0);
#ifdef MATHURGY_SEGMENTED
[[vk::binding(1, 0)]] StructuredBuffer<uint> offsets : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> prefixes : register(u0);
[[vk::binding(3, 0)]] cbuffer Dimensions : register(b0)
#else
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> prefixes : register(u0);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> totals : register(u1);
[[vk::binding(3, 0)]] cbuffer Dimensions : register(b0)
#endif
{
    uint count, padding0, padding1, padding2;
};

groupshared uint tree[256];
#ifdef MATHURGY_SEGMENTED
groupshared uint carry;
#endif

// Work-efficient exclusive scan of a zero-padded tile. Lane zero owns the total.
uint scan_tile(uint t, uint a, uint b)
{
    tree[t] = a;
    tree[t + 128] = b;
    GroupMemoryBarrierWithGroupSync();

    for (uint stride = 1; stride < 256; stride <<= 1)
    {
        uint right = (t + 1) * 2 * stride - 1;
        if (right < 256) tree[right] += tree[right - stride];
        GroupMemoryBarrierWithGroupSync();
    }
    uint total = 0;
    if (t == 0)
    {
        total = tree[255];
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
    return total;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint t = lane.x;
#ifdef MATHURGY_SEGMENTED
    uint first = offsets[group.x], last = offsets[group.x + 1];
    if (t == 0) carry = 0;
    GroupMemoryBarrierWithGroupSync();
    for (uint base = first; base < last; base += 256)
    {
        uint i = base + t, j = i + 128;
        uint a = 0, b = 0;
        if (i < last) a = input_values[i];
        if (j < last) b = input_values[j];
        uint prior = carry;
        uint total = scan_tile(t, a, b);
        if (i < last) prefixes[i] = prior + tree[t];
        if (j < last) prefixes[j] = prior + tree[t + 128];
        if (t == 0) carry = prior + total;
        GroupMemoryBarrierWithGroupSync();
    }
#else
    uint i = group.x * 256 + t, j = i + 128;
    uint a = 0, b = 0;
    if (i < count) a = input_values[i];
    if (j < count) b = input_values[j];
    uint total = scan_tile(t, a, b);
    if (t == 0) totals[group.x] = total;
    if (i < count) prefixes[i] = tree[t];
    if (j < count) prefixes[j] = tree[t + 128];
#endif
}

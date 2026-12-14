[[vk::binding(0, 0)]] StructuredBuffer<uint> input_values : register(t0);
#ifdef MATHURGY_SEGMENTED
[[vk::binding(1, 0)]] StructuredBuffer<uint> offsets : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> prefixes : register(u0);
#else
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> prefixes : register(u0);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> totals : register(u1);
#endif
[[vk::push_constant]] cbuffer Dimensions
{
    uint count, padding0, padding1, padding2;
};

groupshared uint tree[64];
#ifdef MATHURGY_SEGMENTED
groupshared uint carry;
#endif

// Each lane owns four adjacent elements. Scan their register totals
// through a radix-four tree; lane zero retains the complete tile total.
uint scan_tile(uint t, uint value, out uint total)
{
    tree[t] = value;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint stride = 1; stride < 16; stride *= 4)
    {
        uint right = (t + 1) * 4 * stride - 1;
        if (right < 64)
            tree[right] += tree[right - stride] + tree[right - 2*stride] + tree[right - 3*stride];
        GroupMemoryBarrierWithGroupSync();
    }

    total = 0;
    if (t == 0)
    {
        uint a = tree[15], b = tree[31], c = tree[47], d = tree[63];
        tree[15] = 0;
        tree[31] = a;
        tree[47] = a + b;
        tree[63] = a + b + c;
        total = a + b + c + d;
    }
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint stride = 4; stride > 0; stride /= 4)
    {
        uint right = (t + 1) * 4 * stride - 1;
        if (right < 64)
        {
            uint a = tree[right - 3*stride], b = tree[right - 2*stride];
            uint c = tree[right - stride], prefix = tree[right];
            tree[right - 3*stride] = prefix;
            tree[right - 2*stride] = prefix + a;
            tree[right - stride] = prefix + a + b;
            tree[right] = prefix + a + b + c;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    return tree[t];
}

uint4 load_values(uint first, uint last)
{
    uint4 values = uint4(0);
    [unroll]
    for (uint j = 0; j < 4; ++j)
        if (first + j < last) values[j] = input_values[first + j];
    return values;
}

void store_prefixes(uint first, uint last, uint prefix, uint4 values)
{
    [unroll]
    for (uint j = 0; j < 4; ++j)
    {
        if (first + j < last) prefixes[first + j] = prefix;
        prefix += values[j];
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint t = lane.x;
#ifdef MATHURGY_SEGMENTED
    uint first = offsets[group.x], last = offsets[group.x + 1];
    if (t == 0) carry = 0;
    GroupMemoryBarrierWithGroupSync();
    for (uint base = first; base < last; base += 256)
    {
        uint i = base + 4*t;
        uint4 values = load_values(i, last);
        uint prior = carry, total;
        uint prefix = scan_tile(t, values.x + values.y + values.z + values.w, total);
        store_prefixes(i, last, prior + prefix, values);
        if (t == 0) carry = prior + total;
        GroupMemoryBarrierWithGroupSync();
    }
#else
    uint i = group.x * 256 + 4*t;
    uint4 values = load_values(i, count);
    uint total;
    uint prefix = scan_tile(t, values.x + values.y + values.z + values.w, total);
    if (t == 0) totals[group.x] = total;
    store_prefixes(i, count, prefix, values);
#endif
}

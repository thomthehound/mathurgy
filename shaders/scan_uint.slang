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

#ifndef MATHURGY_SUBGROUP_SCAN
groupshared uint tree[64];
#ifdef MATHURGY_SEGMENTED
groupshared uint carry;
#endif

// Each lane owns four adjacent elements. The two radix-four upsweep
// levels retain disjoint subtree totals; each lane reads its exclusive
// prefix directly without a shared-memory downsweep.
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

    total = t == 0 ? tree[15] + tree[31] + tree[47] + tree[63] : 0;
    uint prefix = 0;
    [unroll]
    for (uint j = 0; j < 3; ++j)
    {
        if (j < (t >> 4)) prefix += tree[16*j + 15];
        if (j < ((t >> 2) & 3u)) prefix += tree[(t & 48u) + 4*j + 3];
        if (j < (t & 3u)) prefix += tree[(t & 60u) + j];
    }
    return prefix;
}

#endif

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

#ifdef MATHURGY_SUBGROUP_SCAN
// A complete subgroup owns the entire tile. Logical ordering comes from
// native lane indices, not the mapping of workgroup thread IDs.
uint subgroup_scan_tile(uint base, uint last, uint carry_in)
{
    uint first = base + 8*WaveGetLaneIndex();
    uint4 lo = load_values(first, last);
    uint4 hi = load_values(first+4, last);
    uint a = lo.x + lo.y + lo.z + lo.w;
    uint b = hi.x + hi.y + hi.z + hi.w;
    uint prefix = carry_in + WavePrefixSum(a+b);
#ifdef MATHURGY_SEGMENTED
    uint total = WaveActiveSum(a+b);
#else
    uint total = prefix+a+b;
#endif
    store_prefixes(first, last, prefix, lo);
    store_prefixes(first+4, last, prefix+a, hi);
    return total;
}

[shader("compute")]
#ifdef MATHURGY_WAVE32
[WaveSize(32)]
#endif
[numthreads(32, 1, 1)]
void main(uint3 group : SV_GroupID)
{
#ifdef MATHURGY_SEGMENTED
    uint first = offsets[group.x], last = offsets[group.x+1];
    uint running = 0;
    for (uint base = first; base < last; base += 256)
        running += subgroup_scan_tile(base, last, running);
#else
    uint total = subgroup_scan_tile(group.x*256, count, 0);
    if (WaveGetLaneIndex() == 31) totals[group.x] = total;
#endif
}
#else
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
#endif

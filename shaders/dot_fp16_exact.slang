// Four little-endian limbs of a signed integer scaled by 2^-48.
#ifdef MATHURGY_REDUCE
[[vk::binding(0, 0)]] StructuredBuffer<uint4> input_values : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint4> output_values : register(u0);
#else
[[vk::binding(0, 0)]] StructuredBuffer<uint> input_values : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> rhs : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint4> output_values : register(u0);
#endif
[[vk::push_constant]] cbuffer Dimensions
{
    uint count, width, padding0, padding1;
};

uint4 add_limbs(uint4 a, uint4 b)
{
    uint4 s = a + b;
    uint carry = uint(s.x < a.x);
    uint t = s.y + carry;
    carry = uint(s.y < a.y || t < s.y);
    s.y = t;
    t = s.z + carry;
    carry = uint(s.z < a.z || t < s.z);
    s.z = t;
    s.w += carry;
    return s;
}

#ifndef MATHURGY_REDUCE
uint4 product(uint a, uint b)
{
    uint ea = (a >> 10) & 31u, eb = (b >> 10) & 31u;
    uint ma = (a & 1023u) | (ea != 0 ? 1024u : 0u);
    uint mb = (b & 1023u) | (eb != 0 ? 1024u : 0u);
    uint shift = max(ea, 1u) + max(eb, 1u) - 2u;
    uint p = ma * mb;
    uint offset = shift & 31u;
    uint low = p << offset;
    uint high = offset == 0 ? 0u : p >> (32u - offset);
    uint4 x = shift < 32u ? uint4(low, high, 0, 0) : uint4(0, low, high, 0);
    return ((a ^ b) & 0x8000u) != 0 ? add_limbs(~x, uint4(1, 0, 0, 0)) : x;
}
#endif

groupshared uint4 partial[128];

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint first = group.x * width, last = min(first + width, count);
    uint4 sum = uint4(0, 0, 0, 0);
#ifdef MATHURGY_REDUCE
    for (uint i = first + lane.x; i < last; i += 128)
        sum = add_limbs(sum, input_values[i]);
#else
    for (uint i = first + 2 * lane.x; i < last; i += 256)
    {
        uint a = input_values[i >> 1], b = rhs[i >> 1];
        sum = add_limbs(sum, product(a & 0xffffu, b & 0xffffu));
        if (i + 1 < last)
            sum = add_limbs(sum, product(a >> 16, b >> 16));
    }
#endif
    partial[lane.x] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 64; stride > 0; stride >>= 1)
    {
        if (lane.x < stride)
            partial[lane.x] = add_limbs(partial[lane.x], partial[lane.x + stride]);
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane.x == 0) output_values[group.x] = partial[0];
}

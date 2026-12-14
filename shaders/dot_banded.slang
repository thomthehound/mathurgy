[[vk::binding(0, 0)]] StructuredBuffer<uint> input_values : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> rhs : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<int> partial : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint count, tiles, width, padding;
};

#ifdef MATHURGY_FP32
static const uint band_count = 35;
#else
static const uint band_count = 33;
#endif

// Four independent bins distribute concurrent updates to the same exponent.
groupshared int bands[band_count * 4];

void accumulate(uint a, uint b, uint stripe)
{
#ifdef MATHURGY_FP32
    uint ea = (a >> 23) & 255u, eb = (b >> 23) & 255u;
    uint ma = (a & 0x7fffffu) | (ea != 0 ? 0x800000u : 0u);
    uint mb = (b & 0x7fffffu) | (eb != 0 ? 0x800000u : 0u);
    // One full significand times three byte digits: every component
    // product fits in uint32, and their reconstruction fits in 48 bits.
    uint low = ma * (mb & 255u);
    uint middle = ma * ((mb >> 8) & 255u);
    uint high = ma * (mb >> 16);
    uint t = low + (middle << 8);
    uint p0 = t + (high << 16);
    uint p1 = (middle >> 24) + (high >> 16) + uint(t < low) + uint(p0 < t);
    uint shift = max(ea, 1u) + max(eb, 1u) - 2u;
    uint index = (shift >> 4) * 4 + stripe, offset = shift & 15u;
    uint d0 = p0 << offset;
    uint d1 = (p1 << offset) | (offset != 0 ? p0 >> (32u - offset) : 0u);
    int sign = ((a ^ b) & 0x80000000u) != 0 ? -1 : 1;
    InterlockedAdd(bands[index], sign * int(d0 & 65535u));
    InterlockedAdd(bands[index + 4], sign * int(d0 >> 16));
    InterlockedAdd(bands[index + 8], sign * int(d1 & 65535u));
    InterlockedAdd(bands[index + 12], sign * int(d1 >> 16));
#else
    uint ea = (a >> 7) & 255u, eb = (b >> 7) & 255u;
    uint ma = (a & 127u) | (ea != 0 ? 128u : 0u);
    uint mb = (b & 127u) | (eb != 0 ? 128u : 0u);
    uint shift = max(ea, 1u) + max(eb, 1u) - 2u;
    uint index = (shift >> 4) * 4 + stripe;
    uint product = (ma * mb) << (shift & 15u);
    int sign = ((a ^ b) & 0x8000u) != 0 ? -1 : 1;
    InterlockedAdd(bands[index], sign * int(product & 65535u));
    InterlockedAdd(bands[index + 4], sign * int(product >> 16));
#endif
}

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    for (uint i = lane.x; i < band_count * 4; i += 128) bands[i] = 0;
    GroupMemoryBarrierWithGroupSync();
    uint first = group.x * width, last = min(first + width, count);
    uint stripe = lane.x & 3u;
#ifdef MATHURGY_FP32
    for (uint i = first + lane.x; i < last; i += 128)
        accumulate(input_values[i], rhs[i], stripe);
#else
    for (uint i = first + 2 * lane.x; i < last; i += 256)
    {
        uint a = input_values[i >> 1], b = rhs[i >> 1];
        accumulate(a & 65535u, b & 65535u, stripe);
        if (i + 1 < last) accumulate(a >> 16, b >> 16, stripe);
    }
#endif
    GroupMemoryBarrierWithGroupSync();
    if (lane.x < band_count)
    {
        uint i = 4 * lane.x;
        partial[lane.x * tiles + group.x] = bands[i] + bands[i+1] + bands[i+2] + bands[i+3];
    }
}

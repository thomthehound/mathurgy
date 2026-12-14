[[vk::binding(0, 0)]] StructuredBuffer<uint> input_values : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> rhs : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<int> partial : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint count, tiles, padding0, padding1;
};

#ifdef MATHURGY_FP32
static const uint band_count = 35;
#else
static const uint band_count = 33;
#endif

groupshared int bands[band_count];

void accumulate(uint a, uint b)
{
#ifdef MATHURGY_FP32
    uint ea = (a >> 23) & 255u, eb = (b >> 23) & 255u;
    uint ma = (a & 0x7fffffu) | (ea != 0 ? 0x800000u : 0u);
    uint mb = (b & 0x7fffffu) | (eb != 0 ? 0x800000u : 0u);
    // Two radix-4096 digits per significand. The middle coefficient
    // fits in 25 bits, and the complete product fits in 48 bits.
    uint al = ma & 4095u, ah = ma >> 12;
    uint bl = mb & 4095u, bh = mb >> 12;
    uint low = al * bl, middle = al * bh + ah * bl, high = ah * bh;
    uint t = low + (middle << 12);
    uint p0 = t + (high << 24);
    uint p1 = (middle >> 20) + (high >> 8) + uint(t < low) + uint(p0 < t);
    uint shift = max(ea, 1u) + max(eb, 1u) - 2u;
    uint index = shift >> 4, offset = shift & 15u;
    uint d0 = p0 << offset;
    uint d1 = (p1 << offset) | (offset != 0 ? p0 >> (32u - offset) : 0u);
    int sign = ((a ^ b) & 0x80000000u) != 0 ? -1 : 1;
    InterlockedAdd(bands[index], sign * int(d0 & 65535u));
    InterlockedAdd(bands[index + 1], sign * int(d0 >> 16));
    InterlockedAdd(bands[index + 2], sign * int(d1 & 65535u));
    InterlockedAdd(bands[index + 3], sign * int(d1 >> 16));
#else
    uint ea = (a >> 7) & 255u, eb = (b >> 7) & 255u;
    uint ma = (a & 127u) | (ea != 0 ? 128u : 0u);
    uint mb = (b & 127u) | (eb != 0 ? 128u : 0u);
    uint shift = max(ea, 1u) + max(eb, 1u) - 2u;
    uint index = shift >> 4;
    uint product = (ma * mb) << (shift & 15u);
    int sign = ((a ^ b) & 0x8000u) != 0 ? -1 : 1;
    InterlockedAdd(bands[index], sign * int(product & 65535u));
    InterlockedAdd(bands[index + 1], sign * int(product >> 16));
#endif
}

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    if (lane.x < band_count) bands[lane.x] = 0;
    GroupMemoryBarrierWithGroupSync();
    uint i = 256 * group.x + 2 * lane.x;
    if (i < count)
    {
#ifdef MATHURGY_FP32
        accumulate(input_values[i], rhs[i]);
        if (i + 1 < count) accumulate(input_values[i + 1], rhs[i + 1]);
#else
        uint a = input_values[i >> 1], b = rhs[i >> 1];
        accumulate(a & 65535u, b & 65535u);
        if (i + 1 < count) accumulate(a >> 16, b >> 16);
#endif
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane.x < band_count) partial[lane.x * tiles + group.x] = bands[lane.x];
}

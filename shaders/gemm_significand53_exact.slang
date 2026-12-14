#include "wide_words.slangh"

[[vk::binding(0, 0)]] StructuredBuffer<uint2> a : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint2> b : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint4> c : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint rows, cols, inner, padding;
};

groupshared uint2 tile_a[16][16];
groupshared uint2 tile_b[16][16];

uint2 signed_magnitude(uint2 x)
{
    uint2 m = magnitude(x);
    m.y |= x.y & 0x80000000u;
    return m;
}

// 256 terms per carry interval bound each signed coefficient by
// 8 * 65536 * 256, including the incoming radix-65536 carry.
[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint row = group.y * 16 + lane.y, col = group.x * 16 + lane.x;
    uint4 total = uint4(0);
    for (uint base = 0; base < inner; base += 256)
    {
        int sums[8];
        [unroll]
        for (uint i = 0; i < 8; ++i) sums[i] = 0;
        for (uint k = base; k < min(base + 256, inner); k += 16)
        {
            tile_a[lane.y][lane.x] = signed_magnitude(a[row * inner + k + lane.x]);
            tile_b[lane.y][lane.x] = signed_magnitude(b[(k + lane.y) * cols + col]);
            GroupMemoryBarrierWithGroupSync();
            for (uint j = 0; j < 16; ++j)
            {
                uint2 x = tile_a[lane.y][j], y = tile_b[j][lane.x];
                int sign = ((x.y ^ y.y) >> 31) != 0 ? -1 : 1;
                uint4 xd = uint4(x.x & 65535u, x.x >> 16, x.y & 65535u, (x.y >> 16) & 31u);
                uint4 yd = uint4(y.x & 65535u, y.x >> 16, y.y & 65535u, (y.y >> 16) & 31u);
                [unroll]
                for (uint r = 0; r < 4; ++r)
                    [unroll]
                    for (uint s = 0; s < 4; ++s)
                    {
                        uint p = xd[r] * yd[s];
                        sums[r+s] += sign * int(p & 65535u);
                        sums[r+s+1] += sign * int(p >> 16);
                    }
            }
            GroupMemoryBarrierWithGroupSync();
        }
        int carry = 0;
        uint4 partial = uint4(0);
        [unroll]
        for (uint i = 0; i < 8; ++i)
        {
            int v = sums[i] + carry;
            partial[i/2] |= (asuint(v) & 65535u) << (16 * (i & 1u));
            carry = v >> 16;
        }
        total = add_words(total, partial);
    }
    c[row * cols + col] = total;
}

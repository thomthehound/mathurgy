#include "wide_words.slangh"

[[vk::binding(0, 0)]] StructuredBuffer<uint2> a : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint2> b : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint4> c : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint rows, cols, inner, padding;
};

groupshared int2 tile_a[16][16];
groupshared int2 tile_b[16][16];

// Balanced radix 2^27: both digits fit in signed 28 bits, with
// absolute value at most 2^26 for signed 53-bit magnitudes.
int2 encode(uint2 x)
{
    int lo = asint(x.x << 5) >> 5;
    int hi = asint((x.x >> 27) | (x.y << 5)) + int((x.x >> 26) & 1u);
    return int2(lo, hi);
}

// 512 terms bound the two cross products' combined coefficient by 2^62.
// Carry propagation is outside the contraction loop.
[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint row = group.y * 16 + lane.y, col = group.x * 16 + lane.x;
    uint4 total = uint4(0);
    for (uint base = 0; base < inner; base += 512)
    {
        int64_t p0 = 0, p1 = 0, p2 = 0;
        for (uint k = base; k < min(base + 512, inner); k += 16)
        {
            tile_a[lane.y][lane.x] = encode(a[row * inner + k + lane.x]);
            tile_b[lane.y][lane.x] = encode(b[(k + lane.y) * cols + col]);
            GroupMemoryBarrierWithGroupSync();
            [unroll]
            for (uint j = 0; j < 16; ++j)
            {
                int2 x = tile_a[lane.y][j], y = tile_b[j][lane.x];
                p0 += int64_t(x.x) * int64_t(y.x);
                p1 += int64_t(x.x) * int64_t(y.y);
                p1 += int64_t(x.y) * int64_t(y.x);
                p2 += int64_t(x.y) * int64_t(y.y);
            }
            GroupMemoryBarrierWithGroupSync();
        }
        p1 += p0 >> 27;
        p2 += p1 >> 27;
        uint d0 = uint(p0) & 0x7ffffffu, d1 = uint(p1) & 0x7ffffffu;
        uint4 partial = uint4(d0 | (d1 << 27),
                             (d1 >> 5) | (uint(p2) << 22),
                             uint(p2 >> 10), uint(p2 >> 42));
        total = add_words(total, partial);
    }
    c[row * cols + col] = total;
}

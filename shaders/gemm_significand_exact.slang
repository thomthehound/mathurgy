[[vk::binding(0, 0)]] StructuredBuffer<int> a : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<int> b : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint2> c : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint rows, cols, inner, padding;
};

groupshared int tile_a[16][16];
groupshared int tile_b[16][16];

// Signed magnitudes below 2^24. Three unsigned 24x8 products recover the
// complete 48-bit product; each signed radix-65536 coefficient fits INT32
// for K <= 16384.
int3 product_digits(int a, int b)
{
    uint x = uint(abs(a)), y = uint(abs(b));
    uint low = x * (y & 255u);
    uint middle = x * ((y >> 8) & 255u);
    uint high = x * (y >> 16);
    uint t = low + (middle << 8);
    uint p = t + (high << 16);
    uint q = (middle >> 24) + (high >> 16) + uint(t < low) + uint(p < t);
    int3 digits = int3(p & 65535u, p >> 16, q);
    return (a < 0) != (b < 0) ? -digits : digits;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint row = group.y * 16 + lane.y, col = group.x * 16 + lane.x;
    int3 sum = int3(0);
    for (uint k = 0; k < inner; k += 16)
    {
        tile_a[lane.y][lane.x] = a[row * inner + k + lane.x];
        tile_b[lane.y][lane.x] = b[(k + lane.y) * cols + col];
        GroupMemoryBarrierWithGroupSync();
        [unroll]
        for (uint j = 0; j < 16; ++j)
            sum += product_digits(tile_a[lane.y][j], tile_b[j][lane.x]);
        GroupMemoryBarrierWithGroupSync();
    }
    uint lo = asuint(sum.x) + (asuint(sum.y) << 16);
    uint hi = asuint(sum.x >> 31) + asuint(sum.y >> 16) + asuint(sum.z)
              + uint(lo < asuint(sum.x));
    c[row * cols + col] = uint2(lo, hi);
}

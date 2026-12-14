[[vk::binding(0, 0)]] StructuredBuffer<uint> a : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> b : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint2> c : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint rows, cols, inner, padding;
};

int unpack(uint word, uint index)
{
    return (index & 1u) == 0 ? asint(word << 16) >> 16 : asint(word) >> 16;
}

groupshared int tile_a[16][16];
groupshared int tile_b[16][16];

// At K <= 16384, both sums fit in signed int32 for signed 15-bit inputs.
[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint row = group.y * 16 + lane.y, col = group.x * 16 + lane.x;
    int2 sum = int2(0, 0);
    for (uint k = 0; k < inner; k += 16)
    {
        uint ai = row * inner + k + lane.x;
        uint bi = (k + lane.y) * cols + col;
        tile_a[lane.y][lane.x] = unpack(a[ai >> 1], ai);
        tile_b[lane.y][lane.x] = unpack(b[bi >> 1], bi);
        GroupMemoryBarrierWithGroupSync();
        [unroll]
        for (uint j = 0; j < 16; ++j)
        {
            int p = tile_a[lane.y][j] * tile_b[j][lane.x];
            sum += int2(int(asuint(p) & 65535u), p >> 16);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    uint lo = asuint(sum.x) + (asuint(sum.y) << 16);
    c[row * cols + col] = uint2(lo, asuint(sum.y >> 16) + uint(lo < asuint(sum.x)));
}

[[vk::binding(0, 0)]] StructuredBuffer<int> a : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<int> b : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint2> c : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint rows, cols, inner, padding;
};

#ifdef MATHURGY_SIGNIFICAND_BLOCKED
static const uint block = 2;
#else
static const uint block = 1;
#endif
static const uint tile = 16 * block;

groupshared int tile_a[tile][16];
groupshared int tile_b[16][tile];

// Signed 24-bit magnitudes; K <= 16384 keeps the exact result below 2^62.
// In the FP64 path each 16-term partial has magnitude below 2^52,
// so both its products and additions are exact in binary64.
[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint row = group.y * tile + lane.y, col = group.x * tile + lane.x;
    int64_t sum[block][block];
    [unroll]
    for (uint r = 0; r < block; ++r)
        [unroll]
        for (uint s = 0; s < block; ++s)
            sum[r][s] = 0;
    for (uint k = 0; k < inner; k += 16)
    {
        [unroll]
        for (uint i = 0; i < block; ++i)
        {
            tile_a[lane.y + 16 * i][lane.x] = a[(row + 16 * i) * inner + k + lane.x];
            tile_b[lane.y][lane.x + 16 * i] = b[(k + lane.y) * cols + col + 16 * i];
        }
        GroupMemoryBarrierWithGroupSync();
#ifdef MATHURGY_FP64
        double partial = 0;
        [unroll]
        for (uint j = 0; j < 16; ++j)
            partial += double(tile_a[lane.y][j]) * double(tile_b[j][lane.x]);
        sum[0][0] += int64_t(partial);
#else
        [unroll]
        for (uint j = 0; j < 16; ++j)
        {
            [unroll]
            for (uint r = 0; r < block; ++r)
            {
                int64_t x = int64_t(tile_a[lane.y + 16 * r][j]);
                [unroll]
                for (uint s = 0; s < block; ++s)
                    sum[r][s] += x * int64_t(tile_b[j][lane.x + 16 * s]);
            }
        }
#endif
        GroupMemoryBarrierWithGroupSync();
    }
    [unroll]
    for (uint r = 0; r < block; ++r)
        [unroll]
        for (uint s = 0; s < block; ++s)
            c[(row + 16 * r) * cols + col + 16 * s] =
                uint2(uint(sum[r][s]), uint(sum[r][s] >> 32));
}

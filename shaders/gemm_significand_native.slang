[[vk::binding(0, 0)]] StructuredBuffer<int> a : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<int> b : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint2> c : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint rows, cols, inner, padding;
};

groupshared int tile_a[16][16];
groupshared int tile_b[16][16];

// Signed 24-bit magnitudes; K <= 16384 keeps the exact result below 2^62.
// In the FP64 path each 16-term partial has magnitude below 2^52,
// so both its products and additions are exact in binary64.
[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint row = group.y * 16 + lane.y, col = group.x * 16 + lane.x;
    int64_t sum = 0;
    for (uint k = 0; k < inner; k += 16)
    {
        tile_a[lane.y][lane.x] = a[row * inner + k + lane.x];
        tile_b[lane.y][lane.x] = b[(k + lane.y) * cols + col];
        GroupMemoryBarrierWithGroupSync();
#ifdef MATHURGY_FP64
        double partial = 0;
        [unroll]
        for (uint j = 0; j < 16; ++j)
            partial += double(tile_a[lane.y][j]) * double(tile_b[j][lane.x]);
        sum += int64_t(partial);
#else
        [unroll]
        for (uint j = 0; j < 16; ++j)
            sum += int64_t(tile_a[lane.y][j]) * int64_t(tile_b[j][lane.x]);
#endif
        GroupMemoryBarrierWithGroupSync();
    }
    c[row * cols + col] = uint2(uint(sum), uint(sum >> 32));
}

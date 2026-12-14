[[vk::binding(0, 0)]] StructuredBuffer<uint> a : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> b : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<int> c : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint rows, cols, inner, padding;
};

int unpack_byte(uint word, uint index)
{
    return asint(word << (24 - 8 * (index & 3u))) >> 24;
}

groupshared int tile_a[16][16];
groupshared int tile_b[16][16];

// Complete tiles; the caller bounds K to prevent signed accumulation overflow.
[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint row = group.y * 16 + lane.y;
    uint col = group.x * 16 + lane.x;
    int sum = 0;
    for (uint k = 0; k < inner; k += 16)
    {
        uint ai = row * inner + k + lane.x;
        uint bi = (k + lane.y) * cols + col;
        tile_a[lane.y][lane.x] = unpack_byte(a[ai >> 2], ai);
        tile_b[lane.y][lane.x] = unpack_byte(b[bi >> 2], bi);
        GroupMemoryBarrierWithGroupSync();
        [unroll]
        for (uint j = 0; j < 16; ++j)
            sum += tile_a[lane.y][j] * tile_b[j][lane.x];
        GroupMemoryBarrierWithGroupSync();
    }
    c[row * cols + col] = sum;
}

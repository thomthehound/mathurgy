[[vk::binding(0, 0)]] StructuredBuffer<uint> a : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> b : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint2> c : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint rows, cols, inner, padding;
};

uint pack_bytes(uint4 v)
{
    return v.x | (v.y << 8) | (v.z << 16) | (v.w << 24);
}

uint2 encode(int4 x)
{
    // x = signed low byte + 256 * signed high byte.
    return uint2(pack_bytes(asuint(x) & 255u),
                 pack_bytes(asuint((x + 128) >> 8) & 255u));
}

int unpack(uint word, uint index)
{
    return (index & 1u) == 0 ? asint(word << 16) >> 16 : asint(word) >> 16;
}

#ifdef MATHURGY_REGISTER_BLOCKED
static const uint block = 2;
#else
static const uint block = 1;
#endif
static const uint tile = 16 * block;

groupshared uint2 tile_a[tile][4];
groupshared uint2 tile_b[4][tile];

uint2 reconstruct(int3 p)
{
    uint u0 = asuint(p.x), u1 = asuint(p.y) << 8, u2 = asuint(p.z) << 16;
    uint s = u0 + u1, t = s + u2;
    uint h = asuint(p.x >> 31) + asuint(p.y >> 24) + asuint(p.z >> 16)
             + uint(s < u0) + uint(t < s);
    return uint2(t, h);
}

// Complete tiles; signed 15-bit operands and K <= 16384 bound all three
// coefficients below signed INT32 overflow, including both cross products.
[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint row = group.y * tile + lane.y;
    uint col = group.x * tile + lane.x;
    int3 acc[block][block];
    [unroll]
    for (uint r = 0; r < block; ++r)
        [unroll]
        for (uint c0 = 0; c0 < block; ++c0)
            acc[r][c0] = int3(0);
    for (uint k = 0; k < inner; k += 16)
    {
        if (lane.x < 4)
        {
            [unroll]
            for (uint r = 0; r < block; ++r)
            {
                uint ai = ((row + 16 * r) * inner + k + 4 * lane.x) >> 1;
                uint x = a[ai], y = a[ai + 1];
                tile_a[lane.y + 16 * r][lane.x] = encode(int4(unpack(x, 0), unpack(x, 1),
                                                            unpack(y, 0), unpack(y, 1)));
            }
        }
        if (lane.y < 4)
        {
            [unroll]
            for (uint c0 = 0; c0 < block; ++c0)
            {
                uint bi = (k + 4 * lane.y) * cols + col + 16 * c0;
                tile_b[lane.y][lane.x + 16 * c0] = encode(int4(
                    unpack(b[bi >> 1], bi),
                    unpack(b[(bi + cols) >> 1], bi),
                    unpack(b[(bi + 2 * cols) >> 1], bi),
                    unpack(b[(bi + 3 * cols) >> 1], bi)));
            }
        }
        GroupMemoryBarrierWithGroupSync();
        [unroll]
        for (uint j = 0; j < 4; ++j)
        {
            [unroll]
            for (uint r = 0; r < block; ++r)
            {
                uint2 x = tile_a[lane.y + 16 * r][j];
                [unroll]
                for (uint c0 = 0; c0 < block; ++c0)
                {
                    uint2 y = tile_b[j][lane.x + 16 * c0];
                    int3 p = acc[r][c0];
                    p.x = dot4add_i8packed(x.x, y.x, p.x);
                    p.y = dot4add_i8packed(x.x, y.y, p.y);
                    p.y = dot4add_i8packed(x.y, y.x, p.y);
                    p.z = dot4add_i8packed(x.y, y.y, p.z);
                    acc[r][c0] = p;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    [unroll]
    for (uint r = 0; r < block; ++r)
        [unroll]
        for (uint c0 = 0; c0 < block; ++c0)
            c[(row + 16 * r) * cols + col + 16 * c0] = reconstruct(acc[r][c0]);
}

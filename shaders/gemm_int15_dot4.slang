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

groupshared uint2 tile_a[16][4];
groupshared uint2 tile_b[4][16];

// Complete tiles; signed 15-bit operands and K <= 16384 bound all three
// coefficients below signed INT32 overflow, including both cross products.
[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint row = group.y * 16 + lane.y;
    uint col = group.x * 16 + lane.x;
    int low = 0, cross = 0, high = 0;
    for (uint k = 0; k < inner; k += 16)
    {
        if (lane.x < 4)
        {
            uint ai = (row * inner + k + 4 * lane.x) >> 1;
            uint x = a[ai], y = a[ai + 1];
            tile_a[lane.y][lane.x] = encode(int4(unpack(x, 0), unpack(x, 1),
                                                unpack(y, 0), unpack(y, 1)));
        }
        if (lane.y < 4)
        {
            uint bi = (k + 4 * lane.y) * cols + col;
            tile_b[lane.y][lane.x] = encode(int4(
                unpack(b[bi >> 1], bi),
                unpack(b[(bi + cols) >> 1], bi),
                unpack(b[(bi + 2 * cols) >> 1], bi),
                unpack(b[(bi + 3 * cols) >> 1], bi)));
        }
        GroupMemoryBarrierWithGroupSync();
        [unroll]
        for (uint j = 0; j < 4; ++j)
        {
            uint2 x = tile_a[lane.y][j], y = tile_b[j][lane.x];
            low = dot4add_i8packed(x.x, y.x, low);
            cross = dot4add_i8packed(x.x, y.y, cross);
            cross = dot4add_i8packed(x.y, y.x, cross);
            high = dot4add_i8packed(x.y, y.y, high);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    uint u0 = asuint(low), u1 = asuint(cross) << 8, u2 = asuint(high) << 16;
    uint s = u0 + u1, t = s + u2;
    uint h = asuint(low >> 31) + asuint(cross >> 24) + asuint(high >> 16)
             + uint(s < u0) + uint(t < s);
    c[row * cols + col] = uint2(t, h);
}

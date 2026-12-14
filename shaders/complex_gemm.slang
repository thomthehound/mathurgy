#include "complex_arithmetic.slangh"

[[vk::binding(0, 0)]] StructuredBuffer<float2> a : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float2> b : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float2> c : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint rows, cols, inner, a_row;
    uint a_col, b_row, b_col, c_row;
    uint conjugate_a, conjugate_b, padding0, padding1;
};

// Four complex accumulators per lane. Pad shared rows for transposed loads.
groupshared float2 tile_a[32][17];
groupshared float2 tile_b[16][33];

[shader("compute")]
[numthreads(16,16,1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint row0=group.y*32+lane.y, col0=group.x*32+lane.x;
    float2 sums[4];
    [unroll]
    for (uint i=0; i<4; ++i) sums[i]=0;
    for (uint base=0; base<inner; base+=16)
    {
        uint ar=lane.y, ak=lane.x, bk=lane.y, bc=lane.x;
        if (a_row==1) { ar=lane.x; ak=lane.y; }
        if (b_row==1) { bk=lane.x; bc=lane.y; }
        uint ra=group.y*32+ar, cb=group.x*32+bc;
        uint ka=base+ak, kb=base+bk;
        [unroll]
        for (uint j=0; j<2; ++j)
        {
            uint offset=16*j;
            float2 av=0, bv=0;
            if (ka<inner && ra+offset<rows)
            {
                av=a[(ra+offset)*a_row+ka*a_col];
                av.y=asfloat(asuint(av.y)^conjugate_a);
            }
            if (kb<inner && cb+offset<cols)
            {
                bv=b[kb*b_row+(cb+offset)*b_col];
                bv.y=asfloat(asuint(bv.y)^conjugate_b);
            }
            tile_a[ar+offset][ak]=av;
            tile_b[bk][bc+offset]=bv;
        }
        GroupMemoryBarrierWithGroupSync();
        [unroll]
        for (uint k=0; k<16; ++k)
        {
            float2 x0=tile_a[lane.y][k], x1=tile_a[lane.y+16][k];
            float2 y0=tile_b[k][lane.x], y1=tile_b[k][lane.x+16];
            sums[0]+=complex_product(x0,y0);
            sums[1]+=complex_product(x0,y1);
            sums[2]+=complex_product(x1,y0);
            sums[3]+=complex_product(x1,y1);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    [unroll]
    for (uint i=0; i<4; ++i)
    {
        uint r=row0+(i/2)*16, col=col0+(i%2)*16;
        if (r<rows && col<cols) c[r*c_row+col]=sums[i];
    }
}

#include "complex_arithmetic.slangh"

[[vk::binding(0, 0)]] StructuredBuffer<float2> a : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float2> x : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float2> y : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint rows, inner, row_stride, element_stride;
    uint conjugate_a, tiles, padding1, padding2;
};

typealias ReductionValue = float2;
#include "row_reduce.slangh"

float2 term(uint row, uint k)
{
    float2 v=a[row*row_stride+k*element_stride];
    v.y=asfloat(asuint(v.y)^conjugate_a);
    return complex_product(v,x[k]);
}

[shader("compute")]
[numthreads(128,1,1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    float2 sum=0;
#ifdef MATHURGY_COMPLEX_SPLIT
    uint first=group.y*256, last=min(first+256,inner);
#else
    uint first=0, last=inner;
    if (element_stride>1)
#endif
    {
        uint row=group.x*16+(lane.x&15u);
        if (row<rows)
        {
            for (uint k=first+(lane.x>>4); k<last;)
            {
                sum+=term(row,k);
                if (last-k<=8) break;
                k+=8;
            }
        }
        partial[lane.x]=sum;
        GroupMemoryBarrierWithGroupSync();
        if (lane.x<16 && row<rows)
        {
            float2 even=(partial[lane.x]+partial[lane.x+64])+
                        (partial[lane.x+32]+partial[lane.x+96]);
            float2 odd=(partial[lane.x+16]+partial[lane.x+80])+
                       (partial[lane.x+48]+partial[lane.x+112]);
#ifdef MATHURGY_COMPLEX_SPLIT
            y[row*tiles+group.y]=even+odd;
#else
            y[row]=even+odd;
#endif
        }
        return;
    }
#ifndef MATHURGY_COMPLEX_SPLIT
    for (uint k=lane.x; k<inner;)
    {
        sum+=term(group.x,k);
        if (inner-k<=128) break;
        k+=128;
    }
    sum=row_reduce(sum,lane.x,128);
    if (lane.x==0) y[group.x]=sum;
#endif
}

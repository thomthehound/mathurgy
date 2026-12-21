#include "complex_arithmetic.slangh"

[[vk::binding(0, 0)]] StructuredBuffer<float2> a : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float2> b : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float2> c : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint rows, cols, inner, count;
    uint a_stride, b_stride, c_stride, padding;
};

[shader("compute")]
[numthreads(128,1,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x>=count) return;
    uint area=rows*cols, batch=id.x/area, i=id.x%area;
    uint row=i/cols, col=i%cols;
    uint first_a=batch*a_stride+row*inner, first_b=batch*b_stride+col;
    float2 sum=0;
    for (uint k=0; k<inner; ++k)
        sum+=complex_product(a[first_a+k],b[first_b+k*cols]);
    c[batch*c_stride+i]=sum;
}

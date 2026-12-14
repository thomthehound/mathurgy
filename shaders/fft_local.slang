#include "complex_arithmetic.slangh"

[[vk::binding(0, 0)]] StructuredBuffer<float2> input_values : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float2> roots : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float2> output_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint length, stages, input_pitch, output_pitch;
    uint conjugate_root;
    float scale;
    uint padding0, padding1;
};

groupshared float2 values[1024];

[shader("compute")]
[numthreads(128,1,1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint first=group.x*input_pitch;
    for (uint i=lane.x;i<length;i+=128)
    {
        uint reversed=stages!=0u?reversebits(i)>>(32u-stages):0u;
        values[reversed]=input_values[first+i];
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint width=2;width<=length;width*=2)
    {
        uint half_width=width/2;
        for (uint i=lane.x;i<length/2;i+=128)
        {
            uint j=i%half_width, a=(i/half_width)*width+j, b=a+half_width;
            float2 w=roots[j*(length/width)];
            w.y=asfloat(asuint(w.y)^conjugate_root);
            float2 u=values[a], v=complex_product(values[b],w);
            values[a]=u+v;
            values[b]=u-v;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    uint destination=group.x*output_pitch;
    for (uint i=lane.x;i<length;i+=128)
        output_values[destination+i]=values[i]*scale;
}

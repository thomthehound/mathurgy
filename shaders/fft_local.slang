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

#include "fft_butterfly.slangh"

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
    fft_butterflies(lane.x,length,length,conjugate_root);
    uint destination=group.x*output_pitch;
    for (uint i=lane.x;i<length;i+=128)
        output_values[destination+i]=values[i]*scale;
}

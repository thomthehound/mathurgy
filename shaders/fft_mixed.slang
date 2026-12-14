#include "complex_arithmetic.slangh"

[[vk::binding(0, 0)]] StructuredBuffer<float2> input_values : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float2> roots : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float2> output_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint length, radices, input_pitch, output_pitch;
    uint conjugate_root;
    float scale;
    uint padding0, padding1;
};

#include "fft_mixed_butterfly.slangh"

[shader("compute")]
[numthreads(128,1,1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
#ifdef MATHURGY_FFT_COLUMNS
    uint source=group.y*length*input_pitch+group.x;
    uint destination=group.y*length*output_pitch+group.x;
    uint input_step=input_pitch, output_step=output_pitch;
#else
    uint source=group.x*input_pitch;
    uint destination=group.x*output_pitch;
    const uint input_step=1u, output_step=1u;
#endif
    for (uint i=lane.x;i<length;i+=128) values[i]=input_values[source+i*input_step];
    mixed_butterflies(lane.x,length,radices);
    for (uint i=lane.x;i<length;i+=128)
    {
        uint index=mixed_index(i,length,radices);
        output_values[destination+i*output_step]=values[index]*scale;
    }
}

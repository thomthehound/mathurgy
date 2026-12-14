#include "complex_arithmetic.slangh"

[[vk::binding(0, 0)]] StructuredBuffer<float2> input_values : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float2> roots : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float2> output_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint length, first_factor, second_factor, input_pitch;
    uint output_pitch, conjugate_root, radices;
    float scale;
};

#include "fft_mixed_butterfly.slangh"

[shader("compute")]
[numthreads(128,1,1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint source=group.y*input_pitch, destination=group.y*output_pitch;
#ifdef MATHURGY_FFT_SECOND
    uint local_length=first_factor;
#else
    uint local_length=second_factor;
#endif
    for (uint i=lane.x;i<local_length;i+=128)
    {
#ifdef MATHURGY_FFT_SECOND
        values[i]=twiddle(input_values[source+group.x*first_factor+i],i*group.x);
#else
        values[i]=input_values[source+i*first_factor+group.x];
#endif
    }
    mixed_butterflies(lane.x,local_length,radices);
    for (uint i=lane.x;i<local_length;i+=128)
    {
        float2 z=values[mixed_index(i,local_length,radices)];
#ifdef MATHURGY_FFT_SECOND
        output_values[destination+i*second_factor+group.x]=z*scale;
#else
        output_values[destination+i*first_factor+group.x]=z;
#endif
    }
}

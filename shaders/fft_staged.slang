#include "complex_arithmetic.slangh"

[[vk::binding(0, 0)]] StructuredBuffer<float2> input_values : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float2> roots : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float2> output_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint length, first_factor, second_factor, input_pitch;
    uint output_pitch, conjugate_root;
    float scale;
    uint padding;
};

#include "fft_butterfly.slangh"

#ifdef MATHURGY_FFT_SECOND
float2 fft_root(uint index, uint length, uint conjugate_root)
{
    // Cross-factor twiddles span the full circle.
    uint half_length=length/2;
    bool negate=index>=half_length;
    float2 w=roots[negate?index-half_length:index];
    if (negate) w=-w;
    w.y=asfloat(asuint(w.y)^conjugate_root);
    return w;
}

#endif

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
    uint stages=uint(firstbithigh(local_length));
    for (uint i=lane.x;i<local_length;i+=128)
    {
#ifdef MATHURGY_FFT_SECOND
        float2 v=input_values[source+group.x*first_factor+i];
        v=complex_product(v,fft_root(i*group.x,length,conjugate_root));
#else
        float2 v=input_values[source+i*first_factor+group.x];
#endif
        values[reversebits(i)>>(32u-stages)]=v;
    }
    fft_butterflies(lane.x,local_length,length,conjugate_root);
    for (uint i=lane.x;i<local_length;i+=128)
    {
#ifdef MATHURGY_FFT_SECOND
        output_values[destination+i*second_factor+group.x]=values[i]*scale;
#else
        output_values[destination+i*first_factor+group.x]=values[i];
#endif
    }
}

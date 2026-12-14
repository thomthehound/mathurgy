#include "complex_arithmetic.slangh"

#ifdef MATHURGY_REAL_FORWARD_FIRST
[[vk::binding(0, 0)]] StructuredBuffer<float> input_values : register(t0);
#else
[[vk::binding(0, 0)]] StructuredBuffer<float2> input_values : register(t0);
#endif
[[vk::binding(1, 0)]] StructuredBuffer<float2> roots : register(t1);
#ifdef MATHURGY_REAL_INVERSE_SECOND
[[vk::binding(2, 0)]] RWStructuredBuffer<float> output_values : register(u0);
#else
[[vk::binding(2, 0)]] RWStructuredBuffer<float2> output_values : register(u0);
#endif
[[vk::push_constant]] cbuffer Dimensions
{
    uint length, first_factor, second_factor, input_pitch;
    uint output_pitch, conjugate_root, radices;
    float scale;
};

#include "fft_mixed_butterfly.slangh"

#ifdef MATHURGY_REAL_INVERSE_FIRST
#include "fft_real_pair.slangh"

float2 half_bin(uint source,uint k)
{
    float2 z=input_values[source+k];
    if (k==0u || (length%2u==0u && k==length/2u)) z.y=0.0f;
    return z;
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
    for (uint i=lane.x;i<local_length;i+=128)
    {
#ifdef MATHURGY_FFT_SECOND
#ifdef MATHURGY_REAL_PACKED
        const uint root_index=2*i*group.x;
#else
        const uint root_index=i*group.x;
#endif
        values[i]=twiddle(input_values[source+group.x*first_factor+i],root_index);
#else
        uint k=i*first_factor+group.x;
#ifdef MATHURGY_REAL_FORWARD_FIRST
#ifdef MATHURGY_REAL_PACKED
        values[i]=float2(input_values[source+2*k],input_values[source+2*k+1]);
#else
        values[i]=float2(input_values[source+k],0.0f);
#endif
#elif defined(MATHURGY_REAL_INVERSE_FIRST)
#ifdef MATHURGY_REAL_PACKED
        float2 a=half_bin(source,k), b=conjugated(half_bin(source,length/2u-k));
        values[i]=real_pair(a,b,conjugated(roots[k]),true);
#else
        bool positive=k<=length/2u;
        float2 v=half_bin(source,positive?k:length-k);
        values[i]=positive?v:conjugated(v);
#endif
#else
        values[i]=input_values[source+k];
#endif
#endif
    }
    mixed_butterflies(lane.x,local_length,radices);
    for (uint i=lane.x;i<local_length;i+=128)
    {
        float2 z=values[mixed_index(i,local_length,radices)];
#ifdef MATHURGY_FFT_SECOND
        uint k=i*second_factor+group.x;
#ifdef MATHURGY_REAL_INVERSE_SECOND
#ifdef MATHURGY_REAL_PACKED
        output_values[destination+2*k]=z.x*scale;
        output_values[destination+2*k+1]=z.y*scale;
#else
        output_values[destination+k]=z.x*scale;
#endif
#elif defined(MATHURGY_REAL_ODD_FORWARD_SECOND)
        if (k<=length/2u)
        {
            z*=scale;
            if (k==0u) z.y=0.0f;
            output_values[destination+k]=z;
        }
#else
        output_values[destination+k]=z*scale;
#endif
#else
        output_values[destination+i*first_factor+group.x]=z;
#endif
    }
}

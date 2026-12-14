#include "complex_arithmetic.slangh"

#ifdef MATHURGY_REAL_INVERSE
[[vk::binding(0, 0)]] StructuredBuffer<float2> input_values : register(t0);
[[vk::binding(2, 0)]] RWStructuredBuffer<float> output_values : register(u0);
#else
[[vk::binding(0, 0)]] StructuredBuffer<float> input_values : register(t0);
[[vk::binding(2, 0)]] RWStructuredBuffer<float2> output_values : register(u0);
#endif
[[vk::binding(1, 0)]] StructuredBuffer<float2> roots : register(t1);
[[vk::push_constant]] cbuffer Dimensions
{
    uint length, local_length, radices, input_pitch;
    uint output_pitch, conjugate_root;
    float scale;
    uint padding;
};

#include "fft_mixed_butterfly.slangh"

float2 conjugated(float2 z)
{
    return float2(z.x,-z.y);
}

#ifdef MATHURGY_REAL_INVERSE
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
    uint source=group.x*input_pitch, destination=group.x*output_pitch;
    bool even=length%2u==0u;
    for (uint i=lane.x;i<local_length;i+=128)
    {
#ifdef MATHURGY_REAL_INVERSE
        if (even)
        {
            float2 a=half_bin(source,i), b=conjugated(half_bin(source,local_length-i));
            values[i]=0.5f*(a+b+rotate_minus_i(twiddle(a-b,i)));
        }
        else
        {
            bool positive=i<=length/2u;
            float2 z=half_bin(source,positive?i:length-i);
            values[i]=positive?z:conjugated(z);
        }
#else
        if (even)
            values[i]=float2(input_values[source+2*i],input_values[source+2*i+1]);
        else
            values[i]=float2(input_values[source+i],0.0f);
#endif
    }
    mixed_butterflies(lane.x,local_length,radices);
#ifdef MATHURGY_REAL_INVERSE
    for (uint i=lane.x;i<local_length;i+=128)
    {
        float2 z=values[mixed_index(i,local_length,radices)]*scale;
        if (even)
        {
            output_values[destination+2*i]=z.x;
            output_values[destination+2*i+1]=z.y;
        }
        else
            output_values[destination+i]=z.x;
    }
#else
    for (uint k=lane.x;k<=length/2u;k+=128)
    {
        float2 z;
        if (even)
        {
            uint j=k==local_length?0u:k;
            uint mirror=j==0u?0u:local_length-j;
            float2 a=values[mixed_index(j,local_length,radices)];
            float2 b=conjugated(values[mixed_index(mirror,local_length,radices)]);
            z=0.5f*(a+b+rotate_minus_i(twiddle(a-b,k)));
        }
        else
            z=values[mixed_index(k,local_length,radices)];
        z*=scale;
        if (k==0u || (even && k==local_length)) z.y=0.0f;
        output_values[destination+k]=z;
    }
#endif
}

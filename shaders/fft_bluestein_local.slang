#include "complex_arithmetic.slangh"

#ifdef MATHURGY_BLUESTEIN_REAL_FORWARD
[[vk::binding(0, 0)]] StructuredBuffer<float> input_values : register(t0);
#else
[[vk::binding(0, 0)]] StructuredBuffer<float2> input_values : register(t0);
#endif
[[vk::binding(1, 0)]] StructuredBuffer<float2> roots : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<float2> chirp : register(t2);
[[vk::binding(3, 0)]] StructuredBuffer<float2> spectrum : register(t3);
#ifdef MATHURGY_BLUESTEIN_REAL_INVERSE
[[vk::binding(4, 0)]] RWStructuredBuffer<float> output_values : register(u0);
#else
[[vk::binding(4, 0)]] RWStructuredBuffer<float2> output_values : register(u0);
#endif
[[vk::push_constant]] cbuffer Dimensions
{
    uint length, convolution_length, stages, input_pitch;
    uint output_pitch, conjugate_input;
    float scale;
    uint padding;
};

#include "fft_butterfly.slangh"
#ifdef MATHURGY_BLUESTEIN_REAL_INVERSE
#include "fft_hermitian.slangh"
#endif

uint reversed(uint i)
{
    return stages!=0u?reversebits(i)>>(32u-stages):0u;
}

[shader("compute")]
[numthreads(128,1,1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint source=group.x*input_pitch;
    for (uint i=lane.x;i<convolution_length;i+=128)
    {
        float2 z=0;
        if (i<length)
        {
#ifdef MATHURGY_BLUESTEIN_REAL_FORWARD
            z=float2(input_values[source+i],0.0f);
#elif defined(MATHURGY_BLUESTEIN_REAL_INVERSE)
            z=hermitian_bin(source,i,length);
            z.y=-z.y;
#else
            z=input_values[source+i];
            z.y=asfloat(asuint(z.y)^conjugate_input);
#endif
            z=complex_product(z,chirp[i]);
        }
        values[reversed(i)]=z;
    }
    fft_butterflies(lane.x,convolution_length,convolution_length,0u);

    // Bit reversal is an involution. Each pair has one owner, which
    // reads both values before writing either; no second shared array.
    for (uint i=lane.x;i<convolution_length;i+=128)
    {
        uint j=reversed(i);
        if (i<j)
        {
            float2 a=complex_product(values[i],spectrum[i]);
            float2 b=complex_product(values[j],spectrum[j]);
            values[j]=a;
            values[i]=b;
        }
        else if (i==j)
            values[i]=complex_product(values[i],spectrum[i]);
    }
    fft_butterflies(lane.x,convolution_length,convolution_length,0x80000000u);
    uint destination=group.x*output_pitch;
#ifdef MATHURGY_BLUESTEIN_REAL_FORWARD
    uint output_length=length/2u+1u;
#else
    uint output_length=length;
#endif
    for (uint i=lane.x;i<output_length;i+=128)
    {
        float2 z=complex_product(values[i],chirp[i])*scale;
#ifdef MATHURGY_BLUESTEIN_REAL_INVERSE
        output_values[destination+i]=z.x;
#else
#ifdef MATHURGY_BLUESTEIN_REAL_FORWARD
        if (i==0u || (length%2u==0u && i==length/2u)) z.y=0.0f;
#else
        z.y=asfloat(asuint(z.y)^conjugate_input);
#endif
        output_values[destination+i]=z;
#endif
    }
}

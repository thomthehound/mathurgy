#include "complex_arithmetic.slangh"

[[vk::binding(0, 0)]] StructuredBuffer<float2> input_values : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float2> coefficients : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float2> output_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint length, convolution_length, pitch, conjugate_input;
    float scale;
    uint padding0, padding1, padding2;
};

[shader("compute")]
[numthreads(128,1,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint i=id.x, base=id.y*convolution_length;
#ifdef MATHURGY_BLUESTEIN_PREPARE
    if (i>=convolution_length) return;
    float2 z=0;
    if (i<length)
    {
        z=input_values[id.y*pitch+i];
        z.y=asfloat(asuint(z.y)^conjugate_input);
        z=complex_product(z,coefficients[i]);
    }
    output_values[base+i]=z;
#elif defined(MATHURGY_BLUESTEIN_PRODUCT)
    if (i<convolution_length)
        output_values[base+i]=complex_product(input_values[base+i],coefficients[i]);
#else
    if (i<length)
    {
        float2 z=complex_product(input_values[base+i],coefficients[i])*scale;
        z.y=asfloat(asuint(z.y)^conjugate_input);
        output_values[id.y*pitch+i]=z;
    }
#endif
}

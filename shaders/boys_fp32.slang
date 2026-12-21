#ifdef MATHURGY_BOYS_PACKED
#include "narrow_conversion.slangh"
[[vk::binding(0, 0)]] StructuredBuffer<uint> arguments : register(t0);
#else
[[vk::binding(0, 0)]] StructuredBuffer<float> arguments : register(t0);
#endif
[[vk::binding(1, 0)]] RWStructuredBuffer<float> moments : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint count, order, pitch, padding;
};

[shader("compute")]
[numthreads(128,1,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x>=count) return;
#ifdef MATHURGY_BOYS_PACKED
    uint bits=(arguments[id.x/2]>>((id.x%2)*16))&0xffffu;
    float t=asfloat(widen_bits(bits));
#else
    float t=arguments[id.x];
#endif
    float e=exp(-t), twice_t=2.0f*t;
    uint base=id.x*pitch;
    if (t<32.0f)
    {
        // Positive series seed, followed by stable downward recurrence.
        float term=1.0f/float(2*order+1), sum=term;
        for (uint k=1;k<80;++k)
        {
            term*=twice_t/float(2*order+2*k+1);
            sum+=term;
            if (term<=sum*2.98023223876953125e-8f) break;
        }
        float f=e*sum;
        moments[base+order]=f;
        for (uint m=order;m>0;--m)
        {
            f=(twice_t*f+e)/float(2*m-1);
            moments[base+m-1]=f;
        }
    }
    else
    {
        // At T>=32 the omitted erfc(sqrt(T)) is below FP32 resolution.
        float f=0.886226925452758f/sqrt(t);
        moments[base]=f;
        for (uint m=1;m<=order;++m)
        {
            f=(float(2*m-1)*f-e)/twice_t;
            moments[base+m]=f;
        }
    }
}

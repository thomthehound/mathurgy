[[vk::binding(0, 0)]] StructuredBuffer<float> positions : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> endpoints : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<uint> total : register(t2);
#ifdef MATHURGY_PAIR_VALUES
[[vk::binding(3, 0)]] RWStructuredBuffer<float> output_values : register(u0);
#else
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> output_values : register(u0);
#endif
[[vk::push_constant]] cbuffer Dimensions
{
    uint capacity, input_pitch, output_pitch, grid_width;
    float lx, ly, lz, stiffness;
    float cutoff2;
    uint padding0, padding1, padding2;
};

#include "periodic_pair_math.slangh"

float3 position(uint i)
{
    uint base=i*input_pitch;
    return float3(positions[base],positions[base+1],positions[base+2]);
}

#ifndef MATHURGY_PAIR_VALUES
void add_fp32(uint index, float value)
{
    if (value==0.0f) return;
    uint previous;
    InterlockedOr(output_values[index],0u,previous);
    for (;;)
    {
        uint expected=previous;
        uint next=asuint(asfloat(expected)+value);
        InterlockedCompareExchange(output_values[index],expected,next,previous);
        if (previous==expected) return;
    }
}

#endif

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint count=total[0];
    if (count>capacity) return;
    uint pair=(group.x+group.y*grid_width)*256+lane;
    if (pair>=count) return;
    uint i=endpoints[2*pair], j=endpoints[2*pair+1];
    float3 a=position(i), b=position(j);
    float3 delta=float3(minimum_image(a.x,b.x)*lx,
                        minimum_image(a.y,b.y)*ly,
                        minimum_image(a.z,b.z)*lz);
    precise float h=cutoff2-dot(delta,delta);
#ifdef MATHURGY_PAIR_VALUES
    h=max(h,0.0f);
#else
    if (h<=0.0f) return;
#endif
    float3 f=(2.0f*stiffness*h)*delta;
    float energy=0.25f*stiffness*h*h;
    float3 diagonal=0.5f*delta*f;
    float3 off_diagonal=0.5f*float3(delta.x*f.y,delta.x*f.z,delta.y*f.z);
#ifdef MATHURGY_PAIR_VALUES
    uint base=pair*output_pitch;
    [unroll]
    for (uint c=0;c<3;++c)
    {
        output_values[base+c]=f[c];
        output_values[base+4+c]=diagonal[c];
        output_values[base+7+c]=off_diagonal[c];
    }
    output_values[base+3]=energy;
#else
    uint left=i*output_pitch, right=j*output_pitch;
    [unroll]
    for (uint c=0;c<3;++c)
    {
        add_fp32(left+c,f[c]);
        add_fp32(right+c,-f[c]);
        add_fp32(left+4+c,diagonal[c]);
        add_fp32(right+4+c,diagonal[c]);
        add_fp32(left+7+c,off_diagonal[c]);
        add_fp32(right+7+c,off_diagonal[c]);
    }
    add_fp32(left+3,energy);
    add_fp32(right+3,energy);
#endif
}

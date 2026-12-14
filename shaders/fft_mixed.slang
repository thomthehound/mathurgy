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

groupshared float2 values[1024];

float2 rotate_minus_i(float2 z)
{
    return conjugate_root==0u?float2(z.y,-z.x):float2(-z.y,z.x);
}

float2 twiddle(float2 z,uint index)
{
    float2 w=roots[index];
    w.y=asfloat(asuint(w.y)^conjugate_root);
    return complex_product(z,w);
}

[shader("compute")]
[numthreads(128,1,1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint source=group.x*input_pitch;
    for (uint i=lane.x;i<length;i+=128) values[i]=input_values[source+i];
    GroupMemoryBarrierWithGroupSync();

    uint width=length;
    for (uint code=radices;code!=0u;code>>=3)
    {
        uint radix=code&7u, stride=width/radix, root_step=length/width;
        for (uint i=lane.x;i<length/radix;i+=128)
        {
            uint j=i%stride, base=(i/stride)*width+j, w=j*root_step;
            float2 a=values[base], b=values[base+stride];
            if (radix==2u)
            {
                values[base]=a+b;
                values[base+stride]=twiddle(a-b,w);
            }
            else if (radix==3u)
            {
                float2 c=values[base+2*stride];
                float2 pair=b+c, center=a-0.5f*pair;
                float2 odd=0.8660254037844386f*rotate_minus_i(b-c);
                values[base]=a+pair;
                values[base+stride]=twiddle(center+odd,w);
                values[base+2*stride]=twiddle(center-odd,2*w);
            }
            else
            {
                float2 c=values[base+2*stride], d=values[base+3*stride], e=values[base+4*stride];
                float2 p=b+e, q=c+d, u=b-e, v=c-d;
                float2 even1=a+0.3090169943749474f*p-0.8090169943749474f*q;
                float2 even2=a-0.8090169943749474f*p+0.3090169943749474f*q;
                float2 odd1=rotate_minus_i(0.9510565162951536f*u+0.5877852522924731f*v);
                float2 odd2=rotate_minus_i(0.5877852522924731f*u-0.9510565162951536f*v);
                values[base]=a+p+q;
                values[base+stride]=twiddle(even1+odd1,w);
                values[base+2*stride]=twiddle(even2+odd2,2*w);
                values[base+3*stride]=twiddle(even2-odd2,3*w);
                values[base+4*stride]=twiddle(even1-odd1,4*w);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        width=stride;
    }

    uint destination=group.x*output_pitch;
    for (uint i=lane.x;i<length;i+=128)
    {
        // DIF produces mixed-digit-reversed frequencies. Read them in
        // natural order for contiguous global output stores.
        uint index=0, digits=i, remaining=length;
        for (uint code=radices;code!=0u;code>>=3)
        {
            uint radix=code&7u;
            remaining/=radix;
            index+=(digits%radix)*remaining;
            digits/=radix;
        }
        output_values[destination+i]=values[index]*scale;
    }
}

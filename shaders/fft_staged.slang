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
    const uint lanes_per_transform=128/MATHURGY_FFT_TILE;
    uint transform=lane.x%MATHURGY_FFT_TILE;
    uint element=lane.x/MATHURGY_FFT_TILE;
#ifdef MATHURGY_FFT_SECOND
    // Contiguous loads within each row; use the interleaved shared tile
    // to change lane ownership before the strided output stores.
    uint load_transform=lane.x/lanes_per_transform;
    uint load_lane=lane.x%lanes_per_transform;
    uint load_index=group.x*MATHURGY_FFT_TILE+load_transform;
    for (uint i=load_lane;i<local_length;i+=lanes_per_transform)
    {
        float2 v=input_values[source+load_index*first_factor+i];
        v=complex_product(v,fft_root(i*load_index,length,conjugate_root));
        values[(reversebits(i)>>(32u-stages))*MATHURGY_FFT_TILE+load_transform]=v;
    }
#else
    uint load_index=group.x*MATHURGY_FFT_TILE+transform;
    for (uint i=element;i<local_length;i+=lanes_per_transform)
    {
        float2 v=input_values[source+i*first_factor+load_index];
        values[(reversebits(i)>>(32u-stages))*MATHURGY_FFT_TILE+transform]=v;
    }
#endif
    fft_butterflies(element,local_length,length,conjugate_root,transform);
    uint index=group.x*MATHURGY_FFT_TILE+transform;
    for (uint i=element;i<local_length;i+=lanes_per_transform)
    {
        float2 v=values[i*MATHURGY_FFT_TILE+transform];
#ifdef MATHURGY_FFT_SECOND
        output_values[destination+i*second_factor+index]=v*scale;
#else
        output_values[destination+i*first_factor+index]=v;
#endif
    }
}

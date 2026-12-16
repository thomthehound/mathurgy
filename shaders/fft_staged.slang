#include "complex_arithmetic.slangh"

#if defined(MATHURGY_BLUESTEIN_PREPARE) && defined(MATHURGY_BLUESTEIN_REAL_FORWARD)
[[vk::binding(0, 0)]] StructuredBuffer<float> input_values : register(t0);
#else
[[vk::binding(0, 0)]] StructuredBuffer<float2> input_values : register(t0);
#endif
[[vk::binding(1, 0)]] StructuredBuffer<float2> roots : register(t1);
#if defined(MATHURGY_BLUESTEIN_PREPARE) || defined(MATHURGY_BLUESTEIN_PRODUCT) || defined(MATHURGY_BLUESTEIN_FINISH)
[[vk::binding(2, 0)]] StructuredBuffer<float2> coefficients : register(t2);
#if defined(MATHURGY_BLUESTEIN_FINISH) && defined(MATHURGY_BLUESTEIN_REAL_INVERSE)
[[vk::binding(3, 0)]] RWStructuredBuffer<float> output_values : register(u0);
#else
[[vk::binding(3, 0)]] RWStructuredBuffer<float2> output_values : register(u0);
#endif
#else
[[vk::binding(2, 0)]] RWStructuredBuffer<float2> output_values : register(u0);
#endif
[[vk::push_constant]] cbuffer Dimensions
{
    uint length, first_factor, second_factor, input_pitch;
    uint output_pitch, conjugation;
    float scale;
    uint signal_length;
};

#include "fft_butterfly.slangh"
#if defined(MATHURGY_BLUESTEIN_PREPARE) && defined(MATHURGY_BLUESTEIN_REAL_INVERSE)
#ifdef MATHURGY_BLUESTEIN_PACKED
#include "fft_real_pair.slangh"
#include "fft_packed_blue_input.slangh"
#else
#include "fft_hermitian.slangh"
#endif
#endif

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
    // The chirp endpoints conjugate the signal for inverse Bluestein;
    // the convolution itself always uses forward then inverse FFTs.
#if defined(MATHURGY_BLUESTEIN_PREPARE)
    const uint root_sign=0u;
#elif defined(MATHURGY_BLUESTEIN_FINISH)
    const uint root_sign=0x80000000u;
#else
    const uint root_sign=conjugation;
#endif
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
        v=complex_product(v,fft_root(i*load_index,length,root_sign));
        values[(reversebits(i)>>(32u-stages))*MATHURGY_FFT_TILE+load_transform]=v;
    }
#else
    uint load_index=group.x*MATHURGY_FFT_TILE+transform;
    for (uint i=element;i<local_length;i+=lanes_per_transform)
    {
        uint k=i*first_factor+load_index;
#ifdef MATHURGY_BLUESTEIN_PREPARE
        float2 v=0;
        if (k<signal_length)
        {
#ifdef MATHURGY_BLUESTEIN_REAL_FORWARD
#ifdef MATHURGY_BLUESTEIN_PACKED
            v=float2(input_values[source+2*k],input_values[source+2*k+1]);
#else
            v=float2(input_values[source+k],0.0f);
#endif
#elif defined(MATHURGY_BLUESTEIN_REAL_INVERSE)
#ifdef MATHURGY_BLUESTEIN_PACKED
            v=packed_blue_input(source,k,signal_length,conjugated(coefficients[signal_length+k]));
#else
            v=hermitian_bin(source,k,signal_length);
            v.y=-v.y;
#endif
#else
            v=input_values[source+k];
            v.y=asfloat(asuint(v.y)^conjugation);
#endif
            v=complex_product(v,coefficients[k]);
        }
#else
        float2 v=input_values[source+k];
#endif
        values[(reversebits(i)>>(32u-stages))*MATHURGY_FFT_TILE+transform]=v;
    }
#endif
    fft_butterflies(element,local_length,length,root_sign,transform);
    uint index=group.x*MATHURGY_FFT_TILE+transform;
    for (uint i=element;i<local_length;i+=lanes_per_transform)
    {
        float2 v=values[i*MATHURGY_FFT_TILE+transform];
#ifdef MATHURGY_FFT_SECOND
        uint k=i*second_factor+index;
#ifdef MATHURGY_BLUESTEIN_FINISH
#if defined(MATHURGY_BLUESTEIN_REAL_FORWARD) && !defined(MATHURGY_BLUESTEIN_PACKED)
        if (k<=signal_length/2u)
        {
            v=complex_product(v,coefficients[k])*scale;
            if (k==0u || (signal_length%2u==0u && k==signal_length/2u)) v.y=0.0f;
            output_values[destination+k]=v;
        }
#else
        if (k<signal_length)
        {
            v=complex_product(v,coefficients[k])*scale;
#ifdef MATHURGY_BLUESTEIN_REAL_INVERSE
#ifdef MATHURGY_BLUESTEIN_PACKED
            output_values[destination+2*k]=v.x;
            output_values[destination+2*k+1]=-v.y;
#else
            output_values[destination+k]=v.x;
#endif
#else
            v.y=asfloat(asuint(v.y)^conjugation);
            output_values[destination+k]=v;
#endif
        }
#endif
#elif defined(MATHURGY_BLUESTEIN_PRODUCT)
        output_values[destination+k]=complex_product(v,coefficients[k]);
#else
        output_values[destination+k]=v*scale;
#endif
#else
        output_values[destination+i*first_factor+index]=v;
#endif
    }
}

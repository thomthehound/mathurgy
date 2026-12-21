#include "complex_arithmetic.slangh"
#include "fft_real_pair.slangh"

[[vk::binding(0, 0)]] StructuredBuffer<float2> input_values : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float2> roots : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float2> output_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint half_length, output_pitch;
    float scale;
    uint root_offset;
};

[shader("compute")]
[numthreads(128,1,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint k=id.x;
    if (k>half_length) return;
    uint j=k==half_length?0u:k;
    uint mirror=j==0u?0u:half_length-j;
    uint source=id.y*half_length;
    float2 z=real_pair(input_values[source+j],conjugated(input_values[source+mirror]),roots[root_offset+k],false)*scale;
    if (k==0u || k==half_length) z.y=0.0f;
    output_values[id.y*output_pitch+k]=z;
}

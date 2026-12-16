#ifdef MATHURGY_OVERLAP_RETIRE
[[vk::binding(0, 0)]] RWStructuredBuffer<float> state : register(u0);
[[vk::binding(1, 0)]] RWStructuredBuffer<float> output_values : register(u1);
#else
[[vk::binding(0, 0)]] StructuredBuffer<float> samples : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float> weights : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float> state : register(u0);
[[vk::binding(3, 0)]] RWStructuredBuffer<float> output_values : register(u1);
#endif
[[vk::push_constant]] cbuffer Dimensions
{
    uint length, head, retire, state_pitch;
    uint output_pitch, padding0, padding1, padding2;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint i=id.x;
#ifdef MATHURGY_OVERLAP_RETIRE
    if (i>=retire) return;
#else
    if (i>=length) return;
#endif
    uint slot=head+i;
    if (slot>=length) slot-=length;
    uint base=slot*state_pitch;
    float numerator=state[base], coverage=state[base+1];
#ifndef MATHURGY_OVERLAP_RETIRE
    float w=weights[i];
    numerator+=samples[i]*w;
    coverage+=w;
#endif
    if (i<retire)
    {
        uint dst=i*output_pitch;
        output_values[dst]=coverage>0.0f?numerator/coverage:0.0f;
        output_values[dst+1]=coverage;
        numerator=0.0f;
        coverage=0.0f;
    }
    state[base]=numerator;
    state[base+1]=coverage;
}

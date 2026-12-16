[[vk::binding(0, 0)]] StructuredBuffer<float> gate : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float> values : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float> output_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint cols, gate_pitch, value_pitch, output_pitch;
};
#include "activation.slangh"

[shader("compute")]
[numthreads(128,1,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x>=cols) return;
    output_values[id.y*output_pitch+id.x]=apply_activation(gate[id.y*gate_pitch+id.x],1)
        *values[id.y*value_pitch+id.x];
}

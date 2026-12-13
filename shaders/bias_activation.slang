#include "activation.slangh"

[[vk::binding(0, 0)]] StructuredBuffer<float> input_values : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float> bias : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float> output_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions : register(b0)
{
    uint rows;
    uint cols;
    uint operation;
    uint padding;
};

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint col = id.x, row = id.y;
    if (col >= cols) return;
    uint index = row * cols + col;
    float x = input_values[index] + bias[col];
    output_values[index] = apply_activation(x, operation);
}

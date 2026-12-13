[[vk::binding(0, 0)]] StructuredBuffer<float> input_values : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float> bias : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<float> residual : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<float> output_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions : register(b0)
{
    uint rows;
    uint cols;
    uint padding0;
    uint padding1;
};

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint col = id.x, row = id.y;
    if (col >= cols) return;
    uint index = row * cols + col;
    output_values[index] = residual[index] + (input_values[index] + bias[col]);
}

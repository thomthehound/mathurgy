[[vk::binding(0, 0)]] StructuredBuffer<uint> input_values : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> indices : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> output_values : register(u0);
[[vk::binding(3, 0)]] cbuffer Dimensions : register(b0)
{
    uint count, padding0, padding1, padding2;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x < count) output_values[id.x] = input_values[indices[id.x]];
}

[[vk::binding(0, 0)]] StructuredBuffer<uint> offsets : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> columns : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<float> coefficients : register(t2);
[[vk::binding(3, 0)]] StructuredBuffer<float> vector_values : register(t3);
[[vk::binding(4, 0)]] RWStructuredBuffer<float> output_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions : register(b0)
{
    uint rows, padding0, padding1, padding2;
};

groupshared float partial[128];

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint first = offsets[group.x], last = offsets[group.x + 1];
    float sum = 0.0f;
    for (uint i = first + lane.x; i < last; i += 128)
        sum += coefficients[i] * vector_values[columns[i]];
    partial[lane.x] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 64; stride > 0; stride >>= 1)
    {
        if (lane.x < stride) partial[lane.x] += partial[lane.x + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane.x == 0) output_values[group.x] = partial[0];
}

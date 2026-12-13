#include "activation.slangh"

[[vk::binding(0, 0)]] StructuredBuffer<float> a : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float> b : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<float> bias : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<float> c : register(u0);
[[vk::push_constant]] cbuffer Dimensions : register(b0)
{
    uint rows;
    uint cols;
    uint inner;
    uint operation;
};

groupshared float partial[8][32];

[shader("compute")]
[numthreads(32, 8, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint col = group.x * 32 + lane.x;
    float sum = 0.0f;
    if (col < cols)
        for (uint k = lane.y; k < inner; k += 8)
            sum += a[k] * b[k * cols + col];
    partial[lane.y][lane.x] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint step = 4; step > 0; step >>= 1)
    {
        if (lane.y < step)
            partial[lane.y][lane.x] += partial[lane.y + step][lane.x];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane.y == 0 && col < cols)
        c[col] = apply_activation(partial[0][lane.x] + bias[col], operation);
}

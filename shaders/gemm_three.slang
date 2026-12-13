#include "activation.slangh"

[[vk::binding(0, 0)]] StructuredBuffer<float> a : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float> b : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<float> bias : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<float> c : register(u0);
[[vk::binding(4, 0)]] cbuffer Dimensions : register(b0)
{
    uint rows;
    uint cols;
    uint inner;
    uint operation;
};

// Four independent rows, each reduced across 32 lanes.
groupshared float3 partial[4][32];

[shader("compute")]
[numthreads(32, 4, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint row = group.x * 4 + lane.y;
    float3 sum = float3(0.0f, 0.0f, 0.0f);
    if (row < rows)
    {
        for (uint k = lane.x; k < inner; k += 32)
        {
            float value = a[row * inner + k];
            uint index = 3 * k;
            sum += value * float3(b[index], b[index + 1], b[index + 2]);
        }
    }
    partial[lane.y][lane.x] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint step = 16; step > 0; step >>= 1)
    {
        if (lane.x < step)
            partial[lane.y][lane.x] += partial[lane.y][lane.x + step];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane.x == 0 && row < rows)
    {
        float3 value = partial[lane.y][0];
        c[3 * row] = apply_activation(value.x + bias[0], operation);
        c[3 * row + 1] = apply_activation(value.y + bias[1], operation);
        c[3 * row + 2] = apply_activation(value.z + bias[2], operation);
    }
}

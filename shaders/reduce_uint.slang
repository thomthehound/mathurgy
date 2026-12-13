[[vk::binding(0, 0)]] StructuredBuffer<uint> input_values : register(t0);
#ifdef MATHURGY_SEGMENTED
[[vk::binding(1, 0)]] StructuredBuffer<uint> offsets : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> output_values : register(u0);
[[vk::binding(3, 0)]] cbuffer Dimensions : register(b0)
#else
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> output_values : register(u0);
[[vk::binding(2, 0)]] cbuffer Dimensions : register(b0)
#endif
{
    uint count, width, padding0, padding1;
};

groupshared uint partial[128];

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
#ifdef MATHURGY_SEGMENTED
    uint first = offsets[group.x], last = offsets[group.x + 1];
#else
    uint first = group.x * width, last = min(first + width, count);
#endif
    uint sum = 0;
    for (uint i = first + lane.x; i < last; i += 128)
        sum += input_values[i];
    partial[lane.x] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 64; stride > 0; stride >>= 1)
    {
        if (lane.x < stride) partial[lane.x] += partial[lane.x + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane.x == 0) output_values[group.x] = partial[0];
}

[[vk::binding(0, 0)]] StructuredBuffer<uint> offsets : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> incidence : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<float> edge_gradient : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gradient : register(u0);
[[vk::push_constant]] cbuffer Dimensions : register(b0)
{
    uint rows, padding0, padding1, padding2;
};

groupshared float3 partial[128];

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    float3 sum = float3(0.0f);
    for (uint i = offsets[group.x] + lane.x; i < offsets[group.x + 1]; i += 128)
    {
        uint endpoint = incidence[i], e = 3 * (endpoint / 2);
        float3 g = float3(edge_gradient[e], edge_gradient[e + 1], edge_gradient[e + 2]);
        sum += (endpoint & 1u) == 0 ? g : -g;
    }
    partial[lane.x] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 64; stride > 0; stride >>= 1)
    {
        if (lane.x < stride) partial[lane.x] += partial[lane.x + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane.x == 0)
    {
        [unroll]
        for (uint c = 0; c < 3; ++c) gradient[3 * group.x + c] = partial[0][c];
    }
}

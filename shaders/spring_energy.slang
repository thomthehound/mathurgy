[[vk::binding(0, 0)]] StructuredBuffer<float> positions : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> endpoints : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<float> parameters : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<float> energies : register(u0);
[[vk::binding(4, 0)]] RWStructuredBuffer<float> edge_gradient : register(u1);
[[vk::binding(5, 0)]] cbuffer Dimensions : register(b0)
{
    uint edges, padding0, padding1, padding2;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint e = id.x;
    if (e >= edges) return;
    uint a = 3 * endpoints[2 * e], b = 3 * endpoints[2 * e + 1];
    float3 d = float3(positions[a] - positions[b], positions[a + 1] - positions[b + 1],
                      positions[a + 2] - positions[b + 2]);
    float k = parameters[2 * e], rest = parameters[2 * e + 1];
    float l = length(d), extension = l - rest;
    energies[e] = 0.5f * k * extension * extension;
    // At coincidence, choose the zero generalized gradient.
    float3 g = float3(0.0f);
    if (l > 0.0f) g = (d / l) * (k * extension);
    [unroll]
    for (uint c = 0; c < 3; ++c) edge_gradient[3 * e + c] = g[c];
}

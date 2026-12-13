[[vk::binding(0, 0)]] StructuredBuffer<uint> offsets : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> prefixes : register(u0);
[[vk::push_constant]] cbuffer Dimensions : register(b0)
{
    uint count, padding0, padding1, padding2;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 id : SV_DispatchThreadID)
{
    if (id.x < count) prefixes[id.x] += offsets[group.x];
}

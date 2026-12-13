[[vk::binding(0, 0)]] StructuredBuffer<float> residual : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> state : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float> direction : register(u0);
[[vk::push_constant]] cbuffer Parameters : register(b0)
{
    uint count, padding0, padding1, padding2;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= count || state[0] != 0) return;
    direction[id.x] = residual[id.x] + asfloat(state[3]) * direction[id.x];
}

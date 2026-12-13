[[vk::binding(0, 0)]] StructuredBuffer<float> direction : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float> product : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<uint> state : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<float> solution : register(u0);
[[vk::binding(4, 0)]] RWStructuredBuffer<float> residual : register(u1);
[[vk::push_constant]] cbuffer Parameters : register(b0)
{
    uint count, padding0, padding1, padding2;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= count || state[0] != 0) return;
    float alpha = asfloat(state[3]);
    solution[id.x] += alpha * direction[id.x];
    residual[id.x] -= alpha * product[id.x];
}

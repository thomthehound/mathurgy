[[vk::binding(0, 0)]] StructuredBuffer<float> residual : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> state : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float> direction : register(u0);
#ifdef MATHURGY_COMPLETION_DIRECTION
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> row_args : register(u1);
#endif
[[vk::push_constant]] cbuffer Parameters
{
    uint count, padding0, padding1, padding2;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
#ifdef MATHURGY_COMPLETION_DIRECTION
    if (state[0] != 0)
    {
        if (id.x == 0) row_args[0] = 0;
        return;
    }
#endif
    if (id.x >= count) return;
    direction[id.x] = residual[id.x] + asfloat(state[3]) * direction[id.x];
}

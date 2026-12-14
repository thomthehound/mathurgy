[[vk::binding(0, 0)]] StructuredBuffer<uint> keys : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> values : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> output_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint count, operation, padding0, padding1;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= count) return;
    uint key = keys[id.x], value = values[id.x];
    if (operation == 0) InterlockedAdd(output_values[key], value);
    else if (operation == 1) InterlockedMin(output_values[key], value);
    else InterlockedMax(output_values[key], value);
}

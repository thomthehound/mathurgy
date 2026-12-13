[[vk::binding(0, 0)]] StructuredBuffer<uint> source_values : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> destination_values : register(u0);
[[vk::binding(2, 0)]] cbuffer Dimensions : register(b0)
{
    uint count, mask, padding0, padding1;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x < count) destination_values[id.x] = source_values[id.x] ^ mask;
}

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> output_values : register(u0);
[[vk::binding(1, 0)]] cbuffer Dimensions : register(b0)
{
    uint count, padding0, padding1, padding2;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x < count) output_values[id.x] = id.x;
}

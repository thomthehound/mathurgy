[[vk::binding(0, 0)]] StructuredBuffer<uint> offsets : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> columns : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<float> values : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<float> diagonal_values : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint count, padding0, padding1, padding2;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint row = id.x;
    if (row >= count) return;
    float sum = 0;
    for (uint i = offsets[row]; i < offsets[row + 1]; ++i)
        if (columns[i] == row) sum += values[i];
    diagonal_values[row] = sum;
}

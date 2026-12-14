[[vk::binding(0, 0)]] StructuredBuffer<float> matrix_values : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<float> diagonal_values : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint count, pitch, padding0, padding1;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x < count) diagonal_values[id.x] = matrix_values[id.x * pitch + id.x];
}

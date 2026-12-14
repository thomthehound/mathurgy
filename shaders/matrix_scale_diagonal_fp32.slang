[[vk::binding(0, 0)]] StructuredBuffer<float> diagonal_values : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<float> matrix_values : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint cols, pitch, by_column, padding;
};

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= cols) return;
    matrix_values[id.y * pitch + id.x] *= diagonal_values[by_column != 0 ? id.x : id.y];
}

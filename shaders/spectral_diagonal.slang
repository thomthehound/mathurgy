[[vk::binding(0, 0)]] StructuredBuffer<float> diagonal_values : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<float2> spectrum_values : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint cols, pitch, rows_per_grid, padding;
};

[shader("compute")]
[numthreads(128,1,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x>=cols) return;
    spectrum_values[id.y*pitch+id.x]*=diagonal_values[(id.y%rows_per_grid)*cols+id.x];
}

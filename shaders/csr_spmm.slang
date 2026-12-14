[[vk::binding(0, 0)]] StructuredBuffer<uint> offsets : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> columns : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<float> coefficients : register(t2);
[[vk::binding(3, 0)]] StructuredBuffer<float> rhs : register(t3);
[[vk::binding(4, 0)]] RWStructuredBuffer<float> output_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint cols, rhs_pitch, output_pitch, padding;
};

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint col = id.x, row = id.y;
    if (col >= cols) return;
    float sum = 0;
    uint first = offsets[row], last = offsets[row + 1];
    for (uint i = first; i < last; ++i)
        sum += coefficients[i] * rhs[columns[i] * rhs_pitch + col];
    output_values[row * output_pitch + col] = sum;
}

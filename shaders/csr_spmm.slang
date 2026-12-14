[[vk::binding(0, 0)]] StructuredBuffer<uint> offsets : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> columns : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<float> coefficients : register(t2);
[[vk::binding(3, 0)]] StructuredBuffer<float> rhs : register(t3);
[[vk::binding(4, 0)]] RWStructuredBuffer<float> output_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint cols, rhs_pitch, output_pitch, rows;
};

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    // Power-of-two lane allocation for two columns per lane, capped at 128.
    uint row_lanes = 1u << firstbithigh(min(128u, max(1u, cols-1)));
    uint row = group.y * (128u / row_lanes) + lane.x / row_lanes;
    uint col = group.x * 256 + lane.x % row_lanes;
    if (row >= rows || col >= cols) return;
    uint other = col + row_lanes;
    float sum = 0, second = 0;
    uint first = offsets[row], last = offsets[row + 1];
    for (uint i = first; i < last; ++i)
    {
        float value = coefficients[i];
        uint base = columns[i] * rhs_pitch;
        sum += value * rhs[base + col];
        if (other < cols) second += value * rhs[base + other];
    }
    output_values[row * output_pitch + col] = sum;
    if (other < cols) output_values[row * output_pitch + other] = second;
}

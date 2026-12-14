[[vk::binding(0, 0)]] StructuredBuffer<uint> offsets : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> columns : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<float> coefficients : register(t2);
[[vk::binding(3, 0)]] StructuredBuffer<float> rhs : register(t3);
[[vk::binding(4, 0)]] RWStructuredBuffer<float> output_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint cols, rhs_pitch, output_pitch, rows;
#ifdef MATHURGY_SPMM_PACKED
    uint row_shift, padding0, padding1, padding2;
#endif
};

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
#ifdef MATHURGY_SPMM_PACKED
    // The host selects the power-of-two row width; no dynamic division.
    uint row = id.y * (128u >> row_shift) + (id.x >> row_shift);
    uint col = id.x & ((1u << row_shift) - 1);
    if (row >= rows || col >= cols) return;
    uint other = col + (1u << row_shift);
#else
    uint col = id.x / 128 * 256 + id.x % 128, row = id.y;
    if (col >= cols) return;
    uint other = col + 128;
#endif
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

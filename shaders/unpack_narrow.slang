#include "narrow_conversion.slangh"

[[vk::binding(0, 0)]] StructuredBuffer<uint> packed : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> output_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions : register(b0)
{
    uint rows, cols, padded_rows, padded_cols;
};

[shader("compute")]
[numthreads(32, 4, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint col = 2 * id.x;
    if (id.y >= rows || col >= cols) return;
    uint pair = packed[id.y * (padded_cols / 2) + id.x];
    uint index = id.y * cols + col;
    output_values[index] = widen_bits(pair & 0xffffu);
    if (col + 1 < cols) output_values[index + 1] = widen_bits(pair >> 16);
}

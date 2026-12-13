#include "narrow_conversion.slangh"

[[vk::binding(0, 0)]] StructuredBuffer<uint> source : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> packed : register(u0);
[[vk::push_constant]] cbuffer Dimensions : register(b0)
{
    uint rows, cols, padded_rows, padded_cols;
};

[shader("compute")]
[numthreads(32, 4, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint col = 2 * id.x;
    if (id.y >= padded_rows || col >= padded_cols) return;
    uint x = 0, y = 0;
    if (id.y < rows)
    {
        if (col < cols) x = source[id.y * cols + col];
        if (col + 1 < cols) y = source[id.y * cols + col + 1];
    }
    packed[id.y * (padded_cols / 2) + id.x] =
        narrow_bits(x) | (narrow_bits(y) << 16);
}

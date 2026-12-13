[[vk::binding(0, 0)]] StructuredBuffer<float> source;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> packed;
[[vk::binding(2, 0)]] cbuffer Dimensions
{
    uint rows, cols, padded_rows, padded_cols;
};

[shader("compute")]
[numthreads(32, 4, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint col = 2 * id.x;
    if (id.y >= padded_rows || col >= padded_cols) return;
    float x = 0.0f, y = 0.0f;
    if (id.y < rows)
    {
        if (col < cols) x = source[id.y * cols + col];
        if (col + 1 < cols) y = source[id.y * cols + col + 1];
    }
    packed[id.y * (padded_cols / 2) + id.x] =
        (f32tof16(x) & 0xffffu) | ((f32tof16(y) & 0xffffu) << 16);
}

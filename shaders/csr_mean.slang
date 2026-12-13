[[vk::binding(0, 0)]] StructuredBuffer<float> values : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> offsets : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<uint> neighbors : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<float> output_values : register(u0);
[[vk::binding(4, 0)]] cbuffer Dimensions : register(b0)
{
    uint rows;
    uint cols;
    uint padding0;
    uint padding1;
};

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint col = id.x, row = id.y;
    if (col >= cols) return;
    uint first = offsets[row], last = offsets[row + 1];
    float sum = 0.0f;
    for (uint edge = first; edge < last; ++edge)
        sum += values[neighbors[edge] * cols + col];
    output_values[row * cols + col] = first == last ? 0.0f : sum / float(last - first);
}

[[vk::binding(0, 0)]] StructuredBuffer<float> source;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> output_values;
[[vk::push_constant]] cbuffer Dimensions
{
    uint rows, cols, padded_rows, padded_cols;
};

[shader("compute")]
[numthreads(32, 4, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.y < rows && id.x < cols)
        output_values[id.y * cols + id.x] = source[id.y * padded_cols + id.x];
}

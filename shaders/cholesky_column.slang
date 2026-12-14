[[vk::binding(0, 0)]] StructuredBuffer<uint> status : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<float> matrix_values : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint n, pitch, first, width;
};

float panel_value(uint row, uint j)
{
    return j < width ? matrix_values[row*pitch + first+j] : 0.0f;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint row = first + width + id.x;
    if (row >= n || status[0] != 0xffffffffu) return;
    float solved[16] = {
        panel_value(row, 0), panel_value(row, 1), panel_value(row, 2), panel_value(row, 3),
        panel_value(row, 4), panel_value(row, 5), panel_value(row, 6), panel_value(row, 7),
        panel_value(row, 8), panel_value(row, 9), panel_value(row, 10), panel_value(row, 11),
        panel_value(row, 12), panel_value(row, 13), panel_value(row, 14), panel_value(row, 15)
    };
    for (uint k = 0; k < width; ++k)
    {
        float value = solved[k];
        for (uint j = 0; j < k; ++j)
            value -= solved[j] * matrix_values[(first+k)*pitch + first+j];
        solved[k] = value / matrix_values[(first+k)*pitch + first+k];
    }
    for (uint k = 0; k < width; ++k)
        matrix_values[row*pitch + first+k] = solved[k];
}

[[vk::binding(0, 0)]] StructuredBuffer<uint> status : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<float> matrix_values : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint n, pitch, first, width;
};

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint row = first + width + id.x;
    if (row >= n || status[0] != 0xffffffffu) return;
    float solved[16];
    for (uint k = 0; k < width; ++k)
    {
        float value = matrix_values[row*pitch + first+k];
        for (uint j = 0; j < k; ++j)
            value -= solved[j] * matrix_values[(first+k)*pitch + first+j];
        solved[k] = value / matrix_values[(first+k)*pitch + first+k];
    }
    for (uint k = 0; k < width; ++k)
        matrix_values[row*pitch + first+k] = solved[k];
}

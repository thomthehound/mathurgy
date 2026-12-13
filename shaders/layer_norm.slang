[[vk::binding(0, 0)]] StructuredBuffer<float> input_values : register(t0);
#ifdef MATHURGY_AFFINE_NORM
[[vk::binding(1, 0)]] StructuredBuffer<float> gamma : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<float> beta : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<float> output_values : register(u0);
[[vk::binding(4, 0)]] cbuffer Dimensions : register(b0)
#else
[[vk::binding(1, 0)]] RWStructuredBuffer<float> output_values : register(u0);
[[vk::binding(2, 0)]] cbuffer Dimensions : register(b0)
#endif
{
    uint rows;
    uint cols;
    float epsilon;
    uint padding;
};

groupshared float partial[128];

float reduce_sum(uint lane, float value)
{
    partial[lane] = value;
    GroupMemoryBarrierWithGroupSync();
    for (uint step = 64; step > 0; step >>= 1)
    {
        if (lane < step)
            partial[lane] += partial[lane + step];
        GroupMemoryBarrierWithGroupSync();
    }
    float result = partial[0];
    GroupMemoryBarrierWithGroupSync();
    return result;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
    uint row = group.x;
    uint lane = thread.x;
    float sum = 0.0f;
    for (uint col = lane; col < cols; col += 128)
        sum += input_values[row * cols + col];
    float mean = reduce_sum(lane, sum) / float(cols);
    float squares = 0.0f;
    for (uint col = lane; col < cols; col += 128)
    {
        float centered = input_values[row * cols + col] - mean;
        squares += centered * centered;
    }
    float scale = rsqrt(reduce_sum(lane, squares) / float(cols) + epsilon);
    for (uint col = lane; col < cols; col += 128)
    {
        float value = (input_values[row * cols + col] - mean) * scale;
#ifdef MATHURGY_AFFINE_NORM
        value = value * gamma[col] + beta[col];
#endif
        output_values[row * cols + col] = value;
    }
}

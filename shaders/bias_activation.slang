[[vk::binding(0, 0)]] StructuredBuffer<float> input_values : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float> bias : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float> output_values : register(u0);
[[vk::binding(3, 0)]] cbuffer Dimensions : register(b0)
{
    uint rows;
    uint cols;
    uint operation;
    uint padding;
};

// Evaluate the normal CDF through an erfc approximation, avoiding cancellation
// in the negative tail. Absolute erf approximation error is below 1.5e-7 in real arithmetic.
float gelu_erfc(float x)
{
    float z = abs(x) * 0.7071067811865475f;
    float t = 1.0f / (1.0f + 0.3275911f * z);
    float polynomial = 1.061405429f;
    polynomial = polynomial * t - 1.453152027f;
    polynomial = polynomial * t + 1.421413741f;
    polynomial = polynomial * t - 0.284496736f;
    polynomial = polynomial * t + 0.254829592f;
    float tail = polynomial * t * exp(-z * z);
    return x * (x < 0.0f ? 0.5f * tail : 1.0f - 0.5f * tail);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint col = id.x, row = id.y;
    if (col >= cols) return;
    uint index = row * cols + col;
    float x = input_values[index] + bias[col];
    if (operation == 1)
    {
        float e = exp(-abs(x));
        x = x * (x < 0.0f ? e : 1.0f) / (1.0f + e);
    }
    else if (operation == 2)
        x = gelu_erfc(x);
    else if (operation == 3)
        x = tanh(x);
    output_values[index] = x;
}

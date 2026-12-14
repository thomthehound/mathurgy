[[vk::binding(0, 0)]] StructuredBuffer<float2> x : register(t0);
#if defined(MATHURGY_ADD) || defined(MATHURGY_SUBTRACT) || defined(MATHURGY_MULTIPLY)
[[vk::binding(1, 0)]] StructuredBuffer<float2> y : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float2> output_values : register(u0);
#else
[[vk::binding(1, 0)]] RWStructuredBuffer<float2> output_values : register(u0);
#endif
[[vk::push_constant]] cbuffer Parameters
{
    uint count;
    float factor_real, factor_imag;
    uint padding;
};

float2 complex_product(float2 a, float2 b)
{
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= count) return;
    float2 a = x[id.x];
#if defined(MATHURGY_ADD)
    output_values[id.x] = a + y[id.x];
#elif defined(MATHURGY_SUBTRACT)
    output_values[id.x] = a - y[id.x];
#elif defined(MATHURGY_MULTIPLY)
    output_values[id.x] = complex_product(a, y[id.x]);
#elif defined(MATHURGY_CONJUGATE)
    output_values[id.x] = float2(a.x, -a.y);
#elif defined(MATHURGY_SCALE_REAL)
    output_values[id.x] = factor_real * a;
#elif defined(MATHURGY_SCALE)
    output_values[id.x] = complex_product(a, float2(factor_real, factor_imag));
#endif
}

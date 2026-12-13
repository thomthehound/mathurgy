[[vk::binding(0, 0)]] StructuredBuffer<float> x : register(t0);
#ifdef MATHURGY_INPLACE
#ifdef MATHURGY_RESIDENT_COEFFICIENTS
[[vk::binding(1, 0)]] StructuredBuffer<float> alpha_value : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<float> beta_value : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<float> output_values : register(u0);
[[vk::binding(4, 0)]] cbuffer Parameters : register(b0)
#else
[[vk::binding(1, 0)]] RWStructuredBuffer<float> output_values : register(u0);
[[vk::binding(2, 0)]] cbuffer Parameters : register(b0)
#endif
#else
[[vk::binding(1, 0)]] StructuredBuffer<float> y : register(t1);
#ifdef MATHURGY_RESIDENT_COEFFICIENTS
[[vk::binding(2, 0)]] StructuredBuffer<float> alpha_value : register(t2);
[[vk::binding(3, 0)]] StructuredBuffer<float> beta_value : register(t3);
[[vk::binding(4, 0)]] RWStructuredBuffer<float> output_values : register(u0);
[[vk::binding(5, 0)]] cbuffer Parameters : register(b0)
#else
[[vk::binding(2, 0)]] RWStructuredBuffer<float> output_values : register(u0);
[[vk::binding(3, 0)]] cbuffer Parameters : register(b0)
#endif
#endif
{
    uint count;
    float alpha, beta;
    uint padding;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= count) return;
#ifdef MATHURGY_RESIDENT_COEFFICIENTS
    float a = alpha_value[0], b = beta_value[0];
#else
    float a = alpha, b = beta;
#endif
#ifdef MATHURGY_INPLACE
    float old_y = output_values[id.x];
#else
    float old_y = y[id.x];
#endif
    output_values[id.x] = a * x[id.x] + b * old_y;
}

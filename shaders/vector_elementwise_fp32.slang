#ifdef MATHURGY_SQRT
[[vk::binding(0, 0)]] RWStructuredBuffer<float> result : register(u0);
#else
[[vk::binding(0, 0)]] StructuredBuffer<float> x : register(t0);
#ifdef MATHURGY_MULTIPLY
[[vk::binding(1, 0)]] StructuredBuffer<float> y : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float> result : register(u0);
#else
[[vk::binding(1, 0)]] RWStructuredBuffer<float> result : register(u0);
#endif
#endif
[[vk::push_constant]] cbuffer Parameters
{
    uint count;
    float factor;
    uint padding0, padding1;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= count) return;
#ifdef MATHURGY_SQRT
    result[id.x] = sqrt(result[id.x]);
#elif defined(MATHURGY_MULTIPLY)
    result[id.x] = x[id.x] * y[id.x];
#elif defined(MATHURGY_RECIPROCAL)
    result[id.x] = 1.0f / x[id.x];
#else
    result[id.x] = factor * x[id.x];
#endif
}

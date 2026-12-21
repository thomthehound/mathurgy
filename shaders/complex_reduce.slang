#include "complex_arithmetic.slangh"

[[vk::binding(0, 0)]] StructuredBuffer<float2> input_values : register(t0);
#if defined(MATHURGY_DOT) || defined(MATHURGY_DOTC)
[[vk::binding(1, 0)]] StructuredBuffer<float2> rhs : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float2> output_values : register(u0);
typealias ReductionValue = float2;
#elif defined(MATHURGY_NORM_SQUARED)
[[vk::binding(1, 0)]] RWStructuredBuffer<float> output_values : register(u0);
typealias ReductionValue = float;
#else
[[vk::binding(1, 0)]] RWStructuredBuffer<float2> output_values : register(u0);
typealias ReductionValue = float2;
#endif

[[vk::push_constant]] cbuffer Dimensions
{
    uint count, width, padding0, padding1;
};

#include "row_reduce.slangh"

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint first = group.x * width, last = min(first + width, count);
    ReductionValue sum = 0;
    for (uint i = first + lane.x; i < last; i += 128)
    {
        float2 a = input_values[i];
#if defined(MATHURGY_DOTC)
        sum += complex_product(float2(a.x, -a.y), rhs[i]);
#elif defined(MATHURGY_DOT)
        sum += complex_product(a, rhs[i]);
#elif defined(MATHURGY_NORM_SQUARED)
        sum += dot(a,a);
#else
        sum += a;
#endif
    }
    sum = row_reduce(sum, lane.x, 128);
    if (lane.x == 0) output_values[group.x] = sum;
}

#ifdef MATHURGY_FP32
typealias Value = float;
#else
typealias Value = uint;
#endif

#ifdef MATHURGY_PACKED_DOT
#include "narrow_conversion.slangh"
[[vk::binding(0, 0)]] StructuredBuffer<uint> input_values : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> rhs : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<Value> output_values : register(u0);
#else
[[vk::binding(0, 0)]] StructuredBuffer<Value> input_values : register(t0);
#ifdef MATHURGY_DYNAMIC_SEGMENTS
[[vk::binding(1, 0)]] StructuredBuffer<uint> offsets : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<uint> segment_count : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<Value> output_values : register(u0);
#elif defined(MATHURGY_DOT) || defined(MATHURGY_GEMV)
[[vk::binding(1, 0)]] StructuredBuffer<float> rhs : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<Value> output_values : register(u0);
#elif defined(MATHURGY_SEGMENTED)
[[vk::binding(1, 0)]] StructuredBuffer<uint> offsets : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<Value> output_values : register(u0);
#else
[[vk::binding(1, 0)]] RWStructuredBuffer<Value> output_values : register(u0);
#endif
#endif
[[vk::push_constant]] cbuffer Dimensions
{
    uint count, width, row_stride, element_stride;
};

groupshared Value partial[128];

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint segment = group.x;
#ifdef MATHURGY_DYNAMIC_SEGMENTS
    segment += group.y * width;
    if (segment >= segment_count[0]) return;
#endif
#ifdef MATHURGY_STRIDED_ROWS
    uint first = segment * row_stride;
    Value sum = 0;
    for (uint col = lane.x; col < width;)
    {
#ifdef MATHURGY_GEMV
        sum += input_values[first + col * element_stride] * rhs[col];
#else
        sum += input_values[first + col * element_stride];
#endif
        if (width - col <= 128) break;
        col += 128;
    }
#else
#if defined(MATHURGY_SEGMENTED) || defined(MATHURGY_DYNAMIC_SEGMENTS)
    uint first = offsets[segment], last = offsets[segment + 1];
#else
    uint first = segment * width, last = min(first + width, count);
#endif
    Value sum = 0;
#ifdef MATHURGY_PACKED_DOT
    // Each lane consumes a whole word; the unused final half is not an operand.
    for (uint i = first + 2 * lane.x; i < last; i += 256)
    {
        uint a = input_values[i >> 1], b = rhs[i >> 1];
        sum += asfloat(widen_bits(a & 0xffffu)) * asfloat(widen_bits(b & 0xffffu));
        if (i + 1 < last)
            sum += asfloat(widen_bits(a >> 16)) * asfloat(widen_bits(b >> 16));
    }
#else
    for (uint i = first + lane.x; i < last; i += 128)
#ifdef MATHURGY_DOT
        sum += input_values[i] * rhs[i];
#else
        sum += input_values[i];
#endif
#endif
#endif
    partial[lane.x] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 64; stride > 0; stride >>= 1)
    {
        if (lane.x < stride) partial[lane.x] += partial[lane.x + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane.x == 0) output_values[segment] = partial[0];
}

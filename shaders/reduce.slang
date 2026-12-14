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
#elif defined(MATHURGY_DOT) || defined(MATHURGY_GEMV) || defined(MATHURGY_SQUARED_DISTANCE)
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

#ifdef MATHURGY_SUBGROUP_REDUCTION
groupshared Value subgroup_partials[128];
groupshared uint subgroup_count;

// Elect one writer per native subgroup; neither width nor thread mapping
// enters the reduction. Only the workgroup leader consumes the partials.
Value subgroup_reduce(Value value, uint lane)
{
    if (lane == 0) subgroup_count = 0;
    GroupMemoryBarrierWithGroupSync();
    Value sum = WaveActiveSum(value);
    if (WaveIsFirstLane())
    {
        uint slot;
        InterlockedAdd(subgroup_count, 1u, slot);
        subgroup_partials[slot] = sum;
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0)
    {
        sum = subgroup_partials[0];
        for (uint i = 1; i < subgroup_count; ++i)
            sum += subgroup_partials[i];
    }
    return sum;
}
#else
typealias ReductionValue = Value;
#include "row_reduce.slangh"
#endif

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
#ifdef MATHURGY_PACKED_SEGMENTS
    uint segment = group.x*4 + lane.x/32;
    Value sum = 0;
    if (segment < width)
    {
        uint first=offsets[segment], last=offsets[segment+1];
        for (uint i=first+(lane.x&31u); i<last; i+=32)
            sum += input_values[i];
    }
    // Inactive segment owners still participate in the shared tree barriers.
    sum = row_reduce(sum,lane.x,32);
    if ((lane.x&31u)==0 && segment<width) output_values[segment]=sum;
#else
    uint segment = group.x;
#ifdef MATHURGY_DYNAMIC_SEGMENTS
    segment += group.y * width;
    if (segment >= segment_count[0]) return;
#endif
#ifdef MATHURGY_STRIDED_ROWS
    // Column-oriented access: adjacent lanes own adjacent physical columns,
    // while eight lane rows independently traverse the reduction dimension.
#ifdef MATHURGY_SPLIT_COLUMNS
    const uint first_row = group.y * 256u;
    const uint last_row = min(width, first_row + 256u);
    const uint output_base = group.y * count;
    const bool columns = true;
#else
    const uint first_row = 0, last_row = width, output_base = 0;
    const bool columns = element_stride > 1;
#endif
    if (columns)
    {
        uint output = group.x * 16 + (lane.x & 15u);
        uint local = lane.x >> 4;
        Value column_sum = 0;
        if (output < count)
        {
            for (uint k = first_row + local; k < last_row;)
            {
#ifdef MATHURGY_GEMV
                column_sum += input_values[output + k * element_stride] * rhs[k];
#else
                column_sum += input_values[output + k * element_stride];
#endif
                if (last_row - k <= 8) break;
                k += 8;
            }
        }
        partial[lane.x] = column_sum;
        GroupMemoryBarrierWithGroupSync();
        if (lane.x < 16 && output < count)
        {
            Value even = (partial[lane.x] + partial[lane.x + 64]) +
                         (partial[lane.x + 32] + partial[lane.x + 96]);
            Value odd = (partial[lane.x + 16] + partial[lane.x + 80]) +
                        (partial[lane.x + 48] + partial[lane.x + 112]);
            output_values[output_base + output] = even + odd;
        }
        return;
    }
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
    {
#if defined(MATHURGY_SQUARED_DISTANCE)
        float difference = input_values[i] - rhs[i];
        sum += difference * difference;
#elif defined(MATHURGY_DOT)
        sum += input_values[i] * rhs[i];
#else
        sum += input_values[i];
#endif
    }
#endif
#endif
#ifdef MATHURGY_SUBGROUP_REDUCTION
    sum = subgroup_reduce(sum, lane.x);
#else
    sum = row_reduce(sum, lane.x, 128);
#endif
    if (lane.x == 0) output_values[segment] = sum;
#endif
}

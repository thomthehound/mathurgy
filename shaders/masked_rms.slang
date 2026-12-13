struct Stats
{
    float peak;
    float squares;
    uint count;
    uint padding;
};

#ifdef MATHURGY_RMS_FINAL
[[vk::binding(0, 0)]] StructuredBuffer<Stats> partials : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<float> result : register(u0);
[[vk::binding(2, 0)]] cbuffer Dimensions : register(b0)
#else
[[vk::binding(0, 0)]] StructuredBuffer<float> values : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> pinned : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<Stats> partials : register(u0);
[[vk::binding(3, 0)]] cbuffer Dimensions : register(b0)
#endif
{
    uint count;
    uint padding0;
    uint padding1;
    uint padding2;
};

groupshared float peaks[256];
groupshared float squares[256];
groupshared uint counts[256];

float maximum(uint lane, float value)
{
    peaks[lane] = value;
    GroupMemoryBarrierWithGroupSync();
    for (uint step = 128; step > 0; step >>= 1)
    {
        if (lane < step)
            peaks[lane] = max(peaks[lane], peaks[lane + step]);
        GroupMemoryBarrierWithGroupSync();
    }
    return peaks[0];
}

void reduce_stats(uint lane, float value, uint n)
{
    squares[lane] = value;
    counts[lane] = n;
    GroupMemoryBarrierWithGroupSync();
    for (uint step = 128; step > 0; step >>= 1)
    {
        if (lane < step)
        {
            squares[lane] += squares[lane + step];
            counts[lane] += counts[lane + step];
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
    uint lane = thread.x;
#ifdef MATHURGY_RMS_FINAL
    float local_peak = 0.0f;
    for (uint i = lane; i < count; i += 256)
        local_peak = max(local_peak, partials[i].peak);
    float peak = maximum(lane, local_peak);
    float scale = peak > 0.0f ? peak : 1.0f;
    float local_squares = 0.0f;
    uint local_count = 0;
    for (uint i = lane; i < count; i += 256)
    {
        Stats s = partials[i];
        float ratio = s.peak / scale;
        local_squares += s.squares * ratio * ratio;
        local_count += s.count;
    }
    reduce_stats(lane, local_squares, local_count);
    if (lane == 0)
    {
        float tiny = 1.1754943508222875e-38f;
        float mean_square = squares[0] / float(max(counts[0], 1u));
        result[0] = max(peak * sqrt(max(mean_square, tiny)), tiny);
    }
#else
    uint row = group.x * 256 + lane;
    float3 value = float3(0.0f, 0.0f, 0.0f);
    uint n = 0;
    if (row < count)
    {
        if (pinned[row] == 0)
        {
            value = float3(values[3 * row], values[3 * row + 1], values[3 * row + 2]);
            n = 3;
        }
    }
    float peak = maximum(lane, max(abs(value.x), max(abs(value.y), abs(value.z))));
    float3 scaled = value / (peak > 0.0f ? peak : 1.0f);
    reduce_stats(lane, dot(scaled, scaled), n);
    if (lane == 0)
    {
        Stats s;
        s.peak = peak;
        s.squares = squares[0];
        s.count = counts[0];
        s.padding = 0;
        partials[group.x] = s;
    }
#endif
}

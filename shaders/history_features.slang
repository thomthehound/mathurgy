[[vk::binding(0, 0)]] StructuredBuffer<float> gradient : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float> last_gradient : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<float> last_update : register(t2);
[[vk::binding(3, 0)]] StructuredBuffer<uint> pinned : register(t3);
[[vk::binding(4, 0)]] StructuredBuffer<float> rms : register(t4);
[[vk::binding(5, 0)]] StructuredBuffer<float> log_scale : register(t5);
[[vk::binding(6, 0)]] RWStructuredBuffer<float> features : register(u0);
[[vk::binding(7, 0)]] RWStructuredBuffer<float> raw_gradient : register(u1);
[[vk::push_constant]] cbuffer Dimensions : register(b0)
{
    uint rows;
    uint padding0;
    uint padding1;
    uint padding2;
};

float clip_ratio(float x, float scale)
{
    // Beyond this interval the soft clip rounds to its FP32 saturation value.
    return 10.0f * tanh(clamp(x / scale, -100.0f, 100.0f) * 0.1f);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint row = id.x;
    if (row >= rows) return;
    bool unpinned = pinned[row] == 0;
    [unroll]
    for (uint c = 0; c < 3; ++c)
    {
        uint i = row * 3 + c, j = row * 9 + c;
        float g = unpinned ? gradient[i] : 0.0f;
        raw_gradient[i] = g;
        features[j] = clip_ratio(g, rms[0]);
        features[j + 3] = unpinned ? clip_ratio(last_gradient[i], rms[0]) : 0.0f;
        features[j + 6] = unpinned ? clip_ratio(last_update[i], max(exp(log_scale[c]), 1.1754943508222875e-38f)) : 0.0f;
    }
}

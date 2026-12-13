[[vk::binding(0, 0)]] StructuredBuffer<float> logits : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float> old_log_scale : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float> next_log_scale : register(u0);
[[vk::binding(3, 0)]] RWStructuredBuffer<float> scale : register(u1);
[[vk::push_constant]] cbuffer Parameters : register(b0)
{
    float minimum;
    uint padding0;
    uint padding1;
    uint padding2;
};

[shader("compute")]
[numthreads(3, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint c = id.x;
    float controller = 2.0f * tanh(logits[c] * 0.5f) - 1.0f;
    float next = max(old_log_scale[c] + controller, minimum);
    next_log_scale[c] = next;
    scale[c] = exp(next);
}

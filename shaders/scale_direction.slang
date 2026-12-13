[[vk::binding(0, 0)]] StructuredBuffer<float> direction : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float> scale : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float> update : register(u0);
[[vk::push_constant]] cbuffer Dimensions : register(b0)
{
    uint rows;
    uint padding0;
    uint padding1;
    uint padding2;
};

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint row = id.x;
    if (row >= rows) return;
    [unroll]
    for (uint c = 0; c < 3; ++c)
        update[3 * row + c] = direction[3 * row + c] * scale[c];
}

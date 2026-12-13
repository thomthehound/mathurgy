[[vk::binding(0, 0)]] StructuredBuffer<uint> keys : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> payloads : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<uint> ranks : register(t2);
[[vk::binding(3, 0)]] StructuredBuffer<uint> offsets : register(t3);
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> output_keys : register(u0);
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> output_payloads : register(u1);
[[vk::binding(6, 0)]] cbuffer Dimensions : register(b0)
{
    uint count, shift, tiles, padding;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 id : SV_DispatchThreadID)
{
    if (id.x < count)
    {
        uint key = keys[id.x];
        uint digit = (key >> shift) & 15u;
        uint target = offsets[digit * tiles + group.x] + ranks[id.x];
        output_keys[target] = key;
        output_payloads[target] = payloads[id.x];
    }
}

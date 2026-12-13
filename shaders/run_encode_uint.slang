[[vk::binding(0, 0)]] StructuredBuffer<uint> keys : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> heads : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<uint> prefixes : register(t2);
[[vk::binding(3, 0)]] StructuredBuffer<uint> run_count : register(t3);
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> run_keys : register(u0);
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> offsets : register(u1);
[[vk::push_constant]] cbuffer Dimensions : register(b0)
{
    uint count, padding0, padding1, padding2;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= count) return;
    if (heads[i] != 0)
    {
        uint run = prefixes[i];
        run_keys[run] = keys[i];
        offsets[run] = i;
    }
    if (i == 0) offsets[run_count[0]] = count;
}

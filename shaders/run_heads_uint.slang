[[vk::binding(0, 0)]] StructuredBuffer<uint> keys : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> heads : register(u0);
[[vk::binding(2, 0)]] cbuffer Dimensions : register(b0)
{
    uint count, padding0, padding1, padding2;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= count) return;
    if (i == 0) heads[i] = 1;
    else heads[i] = uint(keys[i] != keys[i - 1]);
}

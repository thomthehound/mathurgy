[[vk::binding(0, 0)]] StructuredBuffer<float> factor : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> status : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint n, pitch, padding0, padding1;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= n) return;
    uint magnitude = asuint(factor[id.x*pitch+id.x]) & 0x7fffffffu;
    if (magnitude == 0 || magnitude >= 0x7f800000u)
    {
        uint previous;
        InterlockedMin(status[0], id.x, previous);
    }
}

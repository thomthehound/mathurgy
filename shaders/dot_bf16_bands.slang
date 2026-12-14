[[vk::binding(0, 0)]] StructuredBuffer<uint> input_values : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> rhs : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<int> partial : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint count, tiles, padding0, padding1;
};

groupshared int bands[33];

void accumulate(uint a, uint b)
{
    uint ea = (a >> 7) & 255u, eb = (b >> 7) & 255u;
    uint ma = (a & 127u) | (ea != 0 ? 128u : 0u);
    uint mb = (b & 127u) | (eb != 0 ? 128u : 0u);
    uint shift = max(ea, 1u) + max(eb, 1u) - 2u;
    uint index = shift >> 4;
    uint product = (ma * mb) << (shift & 15u);
    int sign = ((a ^ b) & 0x8000u) != 0 ? -1 : 1;
    InterlockedAdd(bands[index], sign * int(product & 65535u));
    InterlockedAdd(bands[index + 1], sign * int(product >> 16));
}

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    if (lane.x < 33) bands[lane.x] = 0;
    GroupMemoryBarrierWithGroupSync();
    uint i = 256 * group.x + 2 * lane.x;
    if (i < count)
    {
        uint a = input_values[i >> 1], b = rhs[i >> 1];
        accumulate(a & 65535u, b & 65535u);
        if (i + 1 < count) accumulate(a >> 16, b >> 16);
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane.x < 33) partial[lane.x * tiles + group.x] = bands[lane.x];
}

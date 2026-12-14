[[vk::binding(0, 0)]] StructuredBuffer<int> partial : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint2> result : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint count, shift, first, padding;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= count) return;
    int p = partial[id.x];
    uint2 term = shift >= 32
        ? uint2(0, asuint(p) << (shift & 31))
        : uint2(asuint(p) << (shift & 31),
                shift == 0 ? asuint(p >> 31) : asuint(p >> ((32 - shift) & 31)));
    uint2 old = first != 0 ? uint2(0, 0) : result[id.x];
    uint2 sum = old + term;
    sum.y += uint(sum.x < old.x);
    result[id.x] = sum;
}

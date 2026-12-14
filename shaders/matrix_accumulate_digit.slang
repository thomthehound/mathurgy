[[vk::binding(0, 0)]] StructuredBuffer<int> partial : register(t0);
#ifdef MATHURGY_WIDE_RESULT
#include "wide_words.slangh"
[[vk::binding(1, 0)]] RWStructuredBuffer<uint4> result : register(u0);
#else
[[vk::binding(1, 0)]] RWStructuredBuffer<uint2> result : register(u0);
#endif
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
#ifdef MATHURGY_WIDE_RESULT
    uint4 term = uint4(0);
    uint word = shift >> 5, bits = shift & 31;
    term[word] = asuint(p) << bits;
    for (uint i = word + 1; i < 4; ++i)
        term[i] = asuint(p >> 31);
    if (word < 3 && bits != 0) term[word+1] = asuint(p >> ((32-bits) & 31));
    result[id.x] = add_words(first != 0 ? uint4(0) : result[id.x], term);
#else
    uint2 term = shift >= 32
        ? uint2(0, asuint(p) << (shift & 31))
        : uint2(asuint(p) << (shift & 31),
                shift == 0 ? asuint(p >> 31) : asuint(p >> ((32 - shift) & 31)));
    uint2 old = first != 0 ? uint2(0, 0) : result[id.x];
    uint2 sum = old + term;
    sum.y += uint(sum.x < old.x);
    result[id.x] = sum;
#endif
}

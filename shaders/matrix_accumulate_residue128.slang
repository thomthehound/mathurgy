#include "wide_words.slangh"
[[vk::binding(0, 0)]] StructuredBuffer<int> partial : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint4> result : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint count, modulus, inverse, first;
    uint4 prefix, product;
};

uint remainder(uint4 x)
{
    uint r = 0;
    [unroll]
    for (int i = 3; i >= 0; --i)
    {
        r = ((r << 16) | (x[i] >> 16)) % modulus;
        r = ((r << 16) | (x[i] & 65535u)) % modulus;
    }
    return r;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= count) return;
    uint4 old = first != 0 ? uint4(0) : result[id.x];
    int r = partial[id.x] % int(modulus);
    if (r < 0) r += int(modulus);
    uint t = ((uint(r) + modulus - remainder(old)) * inverse) % modulus;
    uint4 term;
    uint carry = 0;
    [unroll]
    for (uint i = 0; i < 4; ++i)
    {
        uint lo = (prefix[i] & 65535u) * t + carry;
        uint hi = (prefix[i] >> 16) * t + (lo >> 16);
        term[i] = (lo & 65535u) | (hi << 16);
        carry = hi >> 16;
    }
    uint4 sum = add_words(old, term);
    if (any(product != uint4(0)))
    {
        uint4 half_product = (product >> 1) | (uint4(product.yzw, 0) << 31);
        bool greater = false;
        [unroll]
        for (uint i = 0; i < 4; ++i)
            if (sum[i] != half_product[i]) greater = sum[i] > half_product[i];
        if (greater) sum = add_words(sum, add_words(~product, uint4(1,0,0,0)));
    }
    result[id.x] = sum;
}

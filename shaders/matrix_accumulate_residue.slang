[[vk::binding(0, 0)]] StructuredBuffer<int> partial : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint2> result : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint count, modulus, inverse, first;
    uint prefix_lo, prefix_hi, product_lo, product_hi;
};

// Incremental mixed radix reconstruction; the unsigned representative remains
// below the current modulus product until the final centering step.
uint remainder(uint2 x)
{
    uint r = (x.y >> 16) % modulus;
    r = ((r << 16) | (x.y & 65535u)) % modulus;
    r = ((r << 16) | (x.x >> 16)) % modulus;
    return ((r << 16) | (x.x & 65535u)) % modulus;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= count) return;
    uint2 old = first != 0 ? uint2(0, 0) : result[id.x];
    int r = partial[id.x] % int(modulus);
    if (r < 0) r += int(modulus);
    uint t = ((uint(r) + modulus - remainder(old)) * inverse) % modulus;
    uint lo = (prefix_lo & 65535u) * t;
    uint hi = (prefix_lo >> 16) * t + (lo >> 16);
    uint2 term = uint2((lo & 65535u) | (hi << 16), prefix_hi * t + (hi >> 16));
    uint2 sum = old + term;
    sum.y += uint(sum.x < old.x);
    if (product_lo != 0 || product_hi != 0)
    {
        uint2 half_product = uint2((product_lo >> 1) | (product_hi << 31), product_hi >> 1);
        if (sum.y > half_product.y || (sum.y == half_product.y && sum.x > half_product.x))
        {
            uint borrow = uint(sum.x < product_lo);
            sum -= uint2(product_lo, product_hi + borrow);
        }
    }
    result[id.x] = sum;
}

[[vk::binding(0, 0)]] StructuredBuffer<uint> input_words : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> output_words : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint words, modulus, high_digit, padding;
};

#ifdef MATHURGY_SIGNIFICAND53
#include "wide_words.slangh"
uint digit53(uint2 x)
{
    if (modulus != 0)
    {
        uint2 m = magnitude(x);
        uint r = (m.y >> 16) % modulus;
        r = ((r << 16) | (m.y & 65535u)) % modulus;
        r = ((r << 16) | (m.x >> 16)) % modulus;
        r = ((r << 16) | (m.x & 65535u)) % modulus;
        int v = asint(x.y) < 0 ? -int(r) : int(r);
        if (v > int(modulus / 2)) v -= int(modulus);
        if (v < -int(modulus / 2)) v += int(modulus);
        return asuint(v) & 255u;
    }
    uint lo = x.x + 0x80808080u;
    uint hi = x.y + 0x80808080u + uint(lo < x.x);
    uint word = high_digit < 4 ? lo : hi;
    return (((word >> (8 * (high_digit & 3u))) & 255u) - 128u) & 255u;
}
#else
int digit(int x)
{
    if (modulus != 0)
    {
        int m = int(modulus);
        int r = x % m;
        if (r > m / 2) r -= m;
        if (r < -m / 2) r += m;
        return r;
    }
    // Adding the radix-256 bias converts balanced digits to unsigned bytes.
    uint biased = asuint(x) + 0x80808080u;
    return int((biased >> (8 * high_digit)) & 255u) - 128;
}
#endif

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= words) return;
#ifdef MATHURGY_SIGNIFICAND53
    uint i = 8 * id.x;
    uint d0 = digit53(uint2(input_words[i], input_words[i+1]));
    uint d1 = digit53(uint2(input_words[i+2], input_words[i+3]));
    uint d2 = digit53(uint2(input_words[i+4], input_words[i+5]));
    uint d3 = digit53(uint2(input_words[i+6], input_words[i+7]));
#elif defined(MATHURGY_SIGNIFICAND)
    uint d0 = asuint(digit(asint(input_words[4 * id.x]))) & 255u;
    uint d1 = asuint(digit(asint(input_words[4 * id.x + 1]))) & 255u;
    uint d2 = asuint(digit(asint(input_words[4 * id.x + 2]))) & 255u;
    uint d3 = asuint(digit(asint(input_words[4 * id.x + 3]))) & 255u;
#else
    uint a = input_words[2 * id.x], b = input_words[2 * id.x + 1];
    uint d0 = asuint(digit(asint(a << 16) >> 16)) & 255u;
    uint d1 = asuint(digit(asint(a) >> 16)) & 255u;
    uint d2 = asuint(digit(asint(b << 16) >> 16)) & 255u;
    uint d3 = asuint(digit(asint(b) >> 16)) & 255u;
#endif
    output_words[id.x] = d0 | (d1 << 8) | (d2 << 16) | (d3 << 24);
}

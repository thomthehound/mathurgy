[[vk::binding(0, 0)]] StructuredBuffer<uint> input_words : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> output_words : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint words, modulus, high_digit, padding;
};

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
    int lo = ((x + 128) & 255) - 128;
    return high_digit != 0 ? (x - lo) >> 8 : lo;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= words) return;
    uint a = input_words[2 * id.x], b = input_words[2 * id.x + 1];
    uint d0 = asuint(digit(asint(a << 16) >> 16)) & 255u;
    uint d1 = asuint(digit(asint(a) >> 16)) & 255u;
    uint d2 = asuint(digit(asint(b << 16) >> 16)) & 255u;
    uint d3 = asuint(digit(asint(b) >> 16)) & 255u;
    output_words[id.x] = d0 | (d1 << 8) | (d2 << 16) | (d3 << 24);
}

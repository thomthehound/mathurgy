[[vk::binding(0, 0)]] StructuredBuffer<uint4> input_values : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> output_bits : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint count, padding0, padding1, padding2;
};

uint round_bits(uint4 x)
{
    uint sign = x.w & 0x80000000u;
    if (sign != 0)
    {
        x = ~x;
        x.x += 1;
        if (x.x == 0)
        {
            x.y += 1;
            if (x.y == 0)
            {
                x.z += 1;
                if (x.z == 0) x.w += 1;
            }
        }
    }
    int word = 3;
    while (word >= 0)
    {
        if (x[word] != 0) break;
        --word;
    }
    if (word < 0) return 0;
    int highest = 32 * word + int(firstbithigh(x[word]));
    int shift = highest - 23;
    uint significand;
    if (shift <= 0)
        significand = x.x << uint(-shift);
    else
    {
        uint first = uint(shift) >> 5;
        uint offset = uint(shift) & 31u;
        significand = x[first] >> offset;
        if (offset != 0 && first < 3)
            significand |= x[first + 1] << (32u - offset);

        uint guard_index = uint(shift - 1);
        uint guard_word = guard_index >> 5;
        uint guard_bit = guard_index & 31u;
        bool guard = ((x[guard_word] >> guard_bit) & 1u) != 0;
        bool sticky = (x[guard_word] & ((1u << guard_bit) - 1u)) != 0;
        for (uint i = 0; i < guard_word; ++i)
            sticky = sticky || x[i] != 0;
        if (guard && (sticky || (significand & 1u) != 0))
            ++significand;
        if (significand == 0x1000000u)
        {
            significand >>= 1;
            ++highest;
        }
    }
    // All nonzero signed 128-bit values scaled by 2^-48 round to
    // finite normal FP32 values.
    return sign | (uint(highest - 48 + 127) << 23) | (significand & 0x7fffffu);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x < count)
        output_bits[id.x] = round_bits(input_values[id.x]);
}

[[vk::binding(0, 0)]] StructuredBuffer<uint2> input_bands : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> output_bits : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint count, padding0, padding1, padding2;
};

#ifdef MATHURGY_FP32
static const int band_count = 35, scale = -298;
#else
static const int band_count = 33, scale = -266;
#endif

// Keep the leading nonzero digit and its two immediate predecessors.
// Earlier discarded digits contribute only to the sticky bit.
struct LeadingDigits
{
    uint recent;
    bool earlier;
    uint low, high;
    int index;
    bool sticky;
};

void push_digit(inout LeadingDigits s, uint digit, int index)
{
    if (digit != 0)
    {
        s.low = s.recent;
        s.high = digit;
        s.index = index;
        s.sticky = s.earlier;
    }
    s.earlier = s.earlier || (s.recent & 65535u) != 0;
    s.recent = (s.recent >> 16) | (digit << 16);
}

uint round_bits(uint first)
{
    LeadingDigits positive = {0, false, 0, 0, -1, false};
    LeadingDigits negative = positive;
    uint2 carry = uint2(0, 0);
    uint complement_carry = 1;
    // The additional four digits accommodate arbitrary signed int64 bands.
    for (int i = 0; i < band_count + 4; ++i)
    {
        uint2 coefficient = uint2(0, 0);
        if (i < band_count) coefficient = input_bands[first + uint(i)];
        // Compute the carry using the low digit and the separately shifted
        // operands, so the signed 64-bit addition never needs a 65-bit result.
        uint low_sum = (coefficient.x & 65535u) + (carry.x & 65535u);
        uint2 shifted_coefficient = uint2((coefficient.x >> 16) | (coefficient.y << 16),
                                          asuint(asint(coefficient.y) >> 16));
        uint2 shifted_carry = uint2((carry.x >> 16) | (carry.y << 16),
                                    asuint(asint(carry.y) >> 16));
        carry = shifted_coefficient + shifted_carry;
        carry.y += uint(carry.x < shifted_coefficient.x);
        uint prior = carry.x;
        carry.x += low_sum >> 16;
        carry.y += uint(carry.x < prior);

        uint digit = low_sum & 65535u;
        push_digit(positive, digit, i);
        uint complement = (digit ^ 65535u) + complement_carry;
        complement_carry = complement >> 16;
        push_digit(negative, complement & 65535u, i);
    }
    bool neg = (carry.y >> 31) != 0;
    LeadingDigits s = neg ? negative : positive;
    uint sign = neg ? 0x80000000u : 0u;
    if (s.index < 0) return 0;
    int highest = 16 * s.index + int(firstbithigh(s.high));
    if (highest < -150 - scale) return sign;
    if (highest > 127 - scale) return sign | 0x7f800000u;

    // The least FP32 subnormal is 2^-149.
    int shift = max(highest - 23, -149 - scale);
    uint k = uint(shift - 16 * s.index + 32);
    uint significand;
    bool guard, sticky;
    if (k < 32)
    {
        significand = (s.low >> k) | (s.high << (32 - k));
        guard = ((s.low >> (k - 1)) & 1u) != 0;
        sticky = s.sticky || (s.low & ((1u << (k - 1)) - 1u)) != 0;
    }
    else if (k == 32)
    {
        significand = s.high;
        guard = (s.low >> 31) != 0;
        sticky = s.sticky || (s.low & 0x7fffffffu) != 0;
    }
    else
    {
        uint offset = k - 32;
        significand = s.high >> offset;
        guard = ((s.high >> (offset - 1)) & 1u) != 0;
        sticky = s.sticky || s.low != 0 || (s.high & ((1u << (offset - 1)) - 1u)) != 0;
    }
    if (guard && (sticky || (significand & 1u) != 0)) ++significand;
    // For subnormals the rounded significand itself is the encoding,
    // including a carry into the minimum normal.
    if (highest < -126 - scale) return sign | significand;
    if (significand == 0x1000000u)
    {
        significand >>= 1;
        ++highest;
    }
    return sign | (uint(highest + scale + 127) << 23) | (significand & 0x7fffffu);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x < count) output_bits[id.x] = round_bits(uint(band_count) * id.x);
}

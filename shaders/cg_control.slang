[[vk::binding(0, 0)]] StructuredBuffer<float> scalar_value : register(t0);
#ifdef MATHURGY_PRECONDITIONED
[[vk::binding(1, 0)]] StructuredBuffer<float> rho_value : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> state : register(u0);
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> row_args : register(u1);
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> tile_args : register(u2);
#else
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> state : register(u0);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> row_args : register(u1);
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> tile_args : register(u2);
#endif
[[vk::push_constant]] cbuffer Parameters
{
    uint phase;
    float tolerance_squared;
    uint rows, tiles;
};

// Public state: status, completed iterations, squared residual, coefficient.
// Preconditioned execution retains r^T z in the following private word.
bool nonnegative_finite(float value)
{
    return asuint(value) < 0x7f800000u || asuint(value) == 0x80000000u;
}

// Round positive normal binary32 operands to a nearest-even normal quotient.
// Out-of-range results cannot advance the recurrence; retain the boundary
// rounding that can produce the smallest normal value.
// Three radix-256 steps produce 24 fractional bits and an exact remainder.
// The remainder is smaller than a 24-bit divisor, so each step fits uint32.
float positive_ratio_rne(float numerator, float denominator)
{
    uint a = asuint(numerator), b = asuint(denominator);
    int exponent = int(a >> 23) - int(b >> 23) + 127;
    uint x = (a & 0x7fffffu) | 0x800000u;
    uint y = (b & 0x7fffffu) | 0x800000u;
    if (x < y)
    {
        x <<= 1;
        --exponent;
    }
    if (exponent > 254) return asfloat(0x7f800000u);
    if (exponent < 0) return 0.0f;

    uint remainder = x - y, quotient = 1;
    [unroll]
    for (uint i = 0; i < 3; ++i)
    {
        uint dividend = remainder << 8;
        uint digit = dividend / y;
        remainder = dividend - digit * y;
        quotient = (quotient << 8) | digit;
    }

    uint shift = exponent == 0 ? 2u : 1u;
    uint halfway = 1u << (shift - 1);
    uint discarded = quotient & ((halfway << 1) - 1u);
    uint rounded = quotient >> shift;
    rounded += uint(discarded > halfway ||
        (discarded == halfway && (remainder != 0 || (rounded & 1u) != 0)));
    return asfloat((uint(max(exponent, 1) - 1) << 23) + rounded);
}

bool positive_normal(float value)
{
    uint bits = asuint(value);
    return bits >= 0x00800000u && bits < 0x7f800000u;
}

void advance(float value, float next_rho)
{
    if (phase == 0)
    {
        state[0] = !nonnegative_finite(value) ? 2u : (value <= tolerance_squared ? 1u : 0u);
        state[1] = 0;
        state[2] = asuint(value);
        state[3] = 0;
#ifdef MATHURGY_PRECONDITIONED
        float rho = next_rho;
        if (state[0] == 0 && !positive_normal(rho))
            state[0] = 2;
        state[4] = asuint(rho);
#endif
        return;
    }
#ifdef MATHURGY_PRECONDITIONED
    float rho = asfloat(state[4]);
#else
    float rho = asfloat(state[2]);
#endif
    if (phase == 1)
    {
        // A positive curvature is required before modifying the solution.
        if (!positive_normal(rho) || !positive_normal(value))
        {
            state[0] = 2;
            return;
        }
        float alpha = positive_ratio_rne(rho, value);
        if (!positive_normal(alpha))
        {
            state[0] = 2;
            return;
        }
        state[3] = asuint(alpha);
        return;
    }

    // The solution and residual update has already completed.
    state[1] += 1;
    state[2] = asuint(value);
    if (!nonnegative_finite(value))
    {
        state[0] = 2;
        return;
    }
    if (value <= tolerance_squared)
    {
        state[0] = 1;
        return;
    }
#ifdef MATHURGY_PRECONDITIONED
    if (!positive_normal(next_rho))
    {
        state[0] = 2;
        return;
    }
    state[4] = asuint(next_rho);
    float beta = positive_ratio_rne(next_rho, rho);
#else
    if (!positive_normal(value))
    {
        state[0] = 2;
        return;
    }
    float beta = positive_ratio_rne(value, rho);
#endif
    if (!positive_normal(beta))
    {
        state[0] = 2;
        return;
    }
    state[3] = asuint(beta);
}

#ifdef MATHURGY_PRECONDITIONED
typealias Partial = float2;
#else
typealias Partial = float;
#endif
groupshared Partial partial[128];

Partial load_partial(uint i)
{
#ifdef MATHURGY_PRECONDITIONED
    return float2(scalar_value[i], phase == 1 ? 0.0f : rho_value[i]);
#else
    return scalar_value[i];
#endif
}

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 lane : SV_GroupThreadID)
{
    if (tiles == 1 && lane.x != 0) return;
    if (phase != 0 && state[0] != 0) return;
    Partial sum = Partial(0);
    // The solver has at most 256 tiles. The final reduction is the same
    // tree as reduce_fp32, but its result is consumed in this workgroup.
    if (tiles == 1)
    {
        sum = load_partial(0);
    }
    else
    {
        for (uint i = lane.x; i < tiles; i += 128)
            sum += load_partial(i);
        partial[lane.x] = sum;
        GroupMemoryBarrierWithGroupSync();
        for (uint stride = 64; stride > 0; stride >>= 1)
        {
            if (lane.x < stride) partial[lane.x] += partial[lane.x + stride];
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane.x != 0) return;
        sum = partial[0];
    }
#ifdef MATHURGY_PRECONDITIONED
    advance(sum.x, sum.y);
#else
    advance(sum, 0.0f);
#endif
    // Initialize full grids; terminal transitions disable every numerical pass.
    if (phase == 0 || state[0] != 0)
    {
        bool running = state[0] == 0;
        row_args[0] = running ? rows : 0;
        tile_args[0] = running ? tiles : 0;
        row_args[1] = row_args[2] = 1;
        tile_args[1] = tile_args[2] = 1;
    }
}

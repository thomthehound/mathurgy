[[vk::binding(0, 0)]] StructuredBuffer<float> scalar_value : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> state : register(u0);
[[vk::binding(2, 0)]] cbuffer Parameters : register(b0)
{
    uint phase;
    float tolerance_squared;
    uint padding0, padding1;
};

// State words: status, completed iterations, squared residual, coefficient.
bool nonnegative_finite(float value)
{
    return asuint(value) < 0x7f800000u || asuint(value) == 0x80000000u;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void main()
{
    float value = scalar_value[0];
    if (phase == 0)
    {
        state[0] = !nonnegative_finite(value) ? 2u : (value <= tolerance_squared ? 1u : 0u);
        state[1] = 0;
        state[2] = asuint(value);
        state[3] = 0;
        return;
    }
    if (state[0] != 0) return;
    float rho = asfloat(state[2]);
    if (phase == 1)
    {
        // A positive curvature is required before modifying the solution.
        if (!nonnegative_finite(value) || value <= 0.0f)
        {
            state[0] = 2;
            return;
        }
        float alpha = rho / value;
        if (!nonnegative_finite(alpha) || alpha <= 0.0f)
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
    float beta = value / rho;
    if (!nonnegative_finite(beta) || beta <= 0.0f)
    {
        state[0] = 2;
        return;
    }
    state[3] = asuint(beta);
}

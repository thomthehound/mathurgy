[[vk::binding(0, 0)]] StructuredBuffer<float> scalar_value : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> state : register(u0);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> row_args : register(u1);
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> tile_args : register(u2);
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> scalar_args : register(u3);
[[vk::push_constant]] cbuffer Parameters : register(b0)
{
    uint phase;
    float tolerance_squared;
    uint rows, tiles;
};

// State words: status, completed iterations, squared residual, coefficient.
bool nonnegative_finite(float value)
{
    return asuint(value) < 0x7f800000u || asuint(value) == 0x80000000u;
}

void advance()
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

[shader("compute")]
[numthreads(1, 1, 1)]
void main()
{
    if (phase != 0)
        if (state[0] != 0) return;
    advance();
    // Initialize full grids; terminal transitions disable every numerical pass.
    if (phase == 0 || state[0] != 0)
    {
        bool running = state[0] == 0;
        row_args[0] = running ? rows : 0;
        tile_args[0] = running ? tiles : 0;
        scalar_args[0] = running ? 1 : 0;
        row_args[1] = row_args[2] = 1;
        tile_args[1] = tile_args[2] = 1;
        scalar_args[1] = scalar_args[2] = 1;
    }
}

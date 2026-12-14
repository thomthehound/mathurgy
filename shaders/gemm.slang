[[vk::binding(0, 0)]] StructuredBuffer<float> a : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float> b : register(t1);
#if defined(MATHURGY_GEMM_RESIDUAL)
[[vk::binding(2, 0)]] StructuredBuffer<float> bias : register(t2);
[[vk::binding(3, 0)]] StructuredBuffer<float> residual : register(t3);
[[vk::binding(4, 0)]] RWStructuredBuffer<float> c : register(u0);
#elif defined(MATHURGY_GEMM_ACTIVATION)
[[vk::binding(2, 0)]] StructuredBuffer<float> bias : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<float> c : register(u0);
#else
[[vk::binding(2, 0)]] RWStructuredBuffer<float> c : register(u0);
#endif
[[vk::push_constant]] cbuffer Dimensions
{
    uint rows;
    uint cols;
    uint inner;
#ifdef MATHURGY_GEMM_STRIDED
    uint a_row, a_col, b_row, b_col, c_row;
#else
    uint operation;
#endif
};

#ifdef MATHURGY_GEMM_STRIDED
#define A_INDEX(r, k) ((r) * a_row + (k) * a_col)
#define B_INDEX(k, c) ((k) * b_row + (c) * b_col)
#define C_INDEX(r, c) ((r) * c_row + (c))
#else
#define A_INDEX(r, k) ((r) * inner + (k))
#define B_INDEX(k, c) ((k) * cols + (c))
#define C_INDEX(r, c) ((r) * cols + (c))
#endif

#ifdef MATHURGY_GEMM_ACTIVATION
#include "activation.slangh"
#endif

#ifdef MATHURGY_REGISTER_BLOCKED
// Each lane retains a 2x2 output microtile while the group shares the inputs.
groupshared float tile_a[32][16];
groupshared float tile_b[16][32];

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint row0 = group.y * 32 + lane.y, row1 = row0 + 16;
    uint col0 = group.x * 32 + lane.x, col1 = col0 + 16;
    float4 sum = float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint base = 0; base < inner; base += 16)
    {
        uint ka = base + lane.x, kb = base + lane.y;
        float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
        if (ka < inner)
        {
            if (row0 < rows) a0 = a[A_INDEX(row0, ka)];
            if (row1 < rows) a1 = a[A_INDEX(row1, ka)];
        }
        if (kb < inner)
        {
            if (col0 < cols) b0 = b[B_INDEX(kb, col0)];
            if (col1 < cols) b1 = b[B_INDEX(kb, col1)];
        }
        tile_a[lane.y][lane.x] = a0;
        tile_a[lane.y + 16][lane.x] = a1;
        tile_b[lane.y][lane.x] = b0;
        tile_b[lane.y][lane.x + 16] = b1;
        GroupMemoryBarrierWithGroupSync();
        [unroll]
        for (uint k = 0; k < 16; ++k)
        {
            float x0 = tile_a[lane.y][k], x1 = tile_a[lane.y + 16][k];
            float y0 = tile_b[k][lane.x], y1 = tile_b[k][lane.x + 16];
            sum += float4(x0, x0, x1, x1) * float4(y0, y1, y0, y1);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    [unroll]
    for (uint i = 0; i < 4; ++i)
    {
        uint row = row0 + (i / 2) * 16;
        uint col = col0 + (i % 2) * 16;
        if (row < rows && col < cols)
        {
            uint index = C_INDEX(row, col);
#if defined(MATHURGY_GEMM_RESIDUAL)
            c[index] = residual[index] + (sum[i] + bias[col]);
#elif defined(MATHURGY_GEMM_ACTIVATION)
            c[index] = apply_activation(sum[i] + bias[col], operation);
#else
            c[index] = sum[i];
#endif
        }
    }
}
#else
groupshared float tile_a[16][16];
groupshared float tile_b[16][16];

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 lane : SV_GroupThreadID)
{
    float sum = 0.0f;
    for (uint base = 0; base < inner; base += 16)
    {
        uint k_a = base + lane.x;
        uint k_b = base + lane.y;
        float va = 0.0f, vb = 0.0f;
        if (id.y < rows && k_a < inner)
            va = a[A_INDEX(id.y, k_a)];
        if (id.x < cols && k_b < inner)
            vb = b[B_INDEX(k_b, id.x)];
        tile_a[lane.y][lane.x] = va;
        tile_b[lane.y][lane.x] = vb;
        GroupMemoryBarrierWithGroupSync();
        [unroll]
        for (uint k = 0; k < 16; ++k)
            sum += tile_a[lane.y][k] * tile_b[k][lane.x];
        GroupMemoryBarrierWithGroupSync();
    }
    if (id.y < rows && id.x < cols)
    {
        uint index = C_INDEX(id.y, id.x);
#if defined(MATHURGY_GEMM_RESIDUAL)
        c[index] = residual[index] + (sum + bias[id.x]);
#elif defined(MATHURGY_GEMM_ACTIVATION)
        c[index] = apply_activation(sum + bias[id.x], operation);
#else
        c[index] = sum;
#endif
    }
}
#endif

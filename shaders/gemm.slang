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

// Each lane retains a 2x2 or 4x4 output microtile.
// Pad the shared rows so transposed loads do not write a single bank.
#ifdef MATHURGY_GEMM_BLOCKED
static const uint blocks = 4;
#else
static const uint blocks = 2;
#endif
static const uint extent = 16 * blocks;
groupshared float tile_a[extent][17];
groupshared float tile_b[16][extent+1];

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint row0 = group.y * extent + lane.y;
    uint col0 = group.x * extent + lane.x;
#ifdef MATHURGY_GEMM_BLOCKED
    float4 sum[4];
    [unroll]
    for (uint r = 0; r < 4; ++r) sum[r] = float4(0);
#else
    float4 sum = float4(0);
#endif
    for (uint base = 0; base < inner; base += 16)
    {
        uint ar = lane.y, ak = lane.x, bk = lane.y, bc = lane.x;
#ifdef MATHURGY_GEMM_STRIDED
        // The physical contiguous dimension owns adjacent loading lanes.
        if (a_row == 1) { ar = lane.x; ak = lane.y; }
        if (b_row == 1) { bk = lane.x; bc = lane.y; }
#endif
        uint ra = group.y * extent + ar, cb = group.x * extent + bc;
        uint ka = base + ak, kb = base + bk;
        [unroll]
        for (uint j = 0; j < blocks; ++j)
        {
            uint offset = 16*j;
            float av = 0.0f, bv = 0.0f;
            if (ka < inner && ra + offset < rows) av = a[A_INDEX(ra + offset, ka)];
            if (kb < inner && cb + offset < cols) bv = b[B_INDEX(kb, cb + offset)];
            tile_a[ar + offset][ak] = av;
            tile_b[bk][bc + offset] = bv;
        }
        GroupMemoryBarrierWithGroupSync();
        [unroll]
        for (uint k = 0; k < 16; ++k)
        {
#ifdef MATHURGY_GEMM_BLOCKED
            float4 y = float4(tile_b[k][lane.x], tile_b[k][lane.x+16],
                              tile_b[k][lane.x+32], tile_b[k][lane.x+48]);
            [unroll]
            for (uint r = 0; r < 4; ++r)
                sum[r] += tile_a[lane.y+16*r][k] * y;
#else
            float x0 = tile_a[lane.y][k], x1 = tile_a[lane.y + 16][k];
            float y0 = tile_b[k][lane.x], y1 = tile_b[k][lane.x + 16];
            sum += float4(x0, x0, x1, x1) * float4(y0, y1, y0, y1);
#endif
        }
        GroupMemoryBarrierWithGroupSync();
    }
    [unroll]
    for (uint i = 0; i < blocks*blocks; ++i)
    {
        uint row = row0 + (i / blocks) * 16;
        uint col = col0 + (i % blocks) * 16;
        if (row < rows && col < cols)
        {
            uint index = C_INDEX(row, col);
#if defined(MATHURGY_GEMM_BLOCKED)
            c[index] = sum[i/4][i%4];
#elif defined(MATHURGY_GEMM_RESIDUAL)
            c[index] = residual[index] + (sum[i] + bias[col]);
#elif defined(MATHURGY_GEMM_ACTIVATION)
            c[index] = apply_activation(sum[i] + bias[col], operation);
#else
            c[index] = sum[i];
#endif
        }
    }
}

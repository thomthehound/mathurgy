[[vk::binding(0, 0)]] StructuredBuffer<float> a : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float> b : register(t1);
#if defined(MATHURGY_GEMM_RESIDUAL)
[[vk::binding(2, 0)]] StructuredBuffer<float> bias : register(t2);
[[vk::binding(3, 0)]] StructuredBuffer<float> residual : register(t3);
[[vk::binding(4, 0)]] RWStructuredBuffer<float> c : register(u0);
[[vk::binding(5, 0)]] cbuffer Dimensions : register(b0)
#elif defined(MATHURGY_GEMM_ACTIVATION)
[[vk::binding(2, 0)]] StructuredBuffer<float> bias : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<float> c : register(u0);
[[vk::binding(4, 0)]] cbuffer Dimensions : register(b0)
#else
[[vk::binding(2, 0)]] RWStructuredBuffer<float> c : register(u0);
[[vk::binding(3, 0)]] cbuffer Dimensions : register(b0)
#endif
{
    uint rows;
    uint cols;
    uint inner;
    uint operation;
};

#ifdef MATHURGY_GEMM_ACTIVATION
#include "activation.slangh"
#endif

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
            va = a[id.y * inner + k_a];
        if (id.x < cols && k_b < inner)
            vb = b[k_b * cols + id.x];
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
        uint index = id.y * cols + id.x;
#if defined(MATHURGY_GEMM_RESIDUAL)
        c[index] = residual[index] + (sum + bias[id.x]);
#elif defined(MATHURGY_GEMM_ACTIVATION)
        c[index] = apply_activation(sum + bias[id.x], operation);
#else
        c[index] = sum;
#endif
    }
}

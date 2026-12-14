[[vk::binding(0, 0)]] RWStructuredBuffer<float> matrix_values : register(u0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> status : register(u1);
[[vk::push_constant]] cbuffer Parameters
{
    uint n, pitch, first, width;
};

#ifdef MATHURGY_CHOLESKY_WIDE
static const uint panel_extent = 32;
#else
static const uint panel_extent = 16;
#endif

// Each lane owns a register microtile; only the pivot and normalized
// column cross lane boundaries.
static const uint blocks = panel_extent/16;
groupshared float pivot_value;
groupshared float column[panel_extent];

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 lane : SV_GroupThreadID)
{
    if (status[0] != 0xffffffffu) return;
    float values[blocks*blocks];
    [unroll]
    for (uint i=0; i<blocks*blocks; ++i)
    {
        uint row = lane.y+16*(i/blocks), col = lane.x+16*(i%blocks);
        values[i] = row < width && col <= row ?
            matrix_values[(first+row)*pitch+first+col] : 0.0f;
    }
    if (lane.x == 0 && lane.y == 0) pivot_value = values[0];
    GroupMemoryBarrierWithGroupSync();
    for (uint k=0; k<width; ++k)
    {
        float pivot = pivot_value;
        if (!(asuint(pivot)>0u && asuint(pivot)<0x7f800000u))
        {
            if (lane.x == 0 && lane.y == 0) status[0] = first+k;
            return;
        }
        [unroll]
        for (uint i=0; i<blocks*blocks; ++i)
        {
            uint row = lane.y+16*(i/blocks), col = lane.x+16*(i%blocks);
            if (row < width && col == k && row >= k)
            {
                float root = sqrt(pivot);
                if (row == k) values[i] = root;
                else
                {
                    values[i] /= root;
                    column[row] = values[i];
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
        [unroll]
        for (uint i=0; i<blocks*blocks; ++i)
        {
            uint row = lane.y+16*(i/blocks), col = lane.x+16*(i%blocks);
            if (row < width && col <= row && col > k)
            {
                values[i] -= column[row]*column[col];
                if (row == k+1 && col == row) pivot_value = values[i];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    [unroll]
    for (uint i=0; i<blocks*blocks; ++i)
    {
        uint row = lane.y+16*(i/blocks), col = lane.x+16*(i%blocks);
        if (row < width && col <= row)
            matrix_values[(first+row)*pitch+first+col] = values[i];
    }
}

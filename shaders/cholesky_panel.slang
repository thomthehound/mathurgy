[[vk::binding(0, 0)]] RWStructuredBuffer<float> matrix_values : register(u0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> status : register(u1);
[[vk::push_constant]] cbuffer Parameters
{
    uint n, pitch, first, width;
};

static const uint panel_extent = 16;

// Each lane owns one lower-triangular element; only the pivot and
// normalized column cross lane boundaries.
groupshared float pivot_value;
groupshared float column[panel_extent];

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 lane : SV_GroupThreadID)
{
    if (status[0] != 0xffffffffu) return;
    uint row = lane.y, col = lane.x;
    float value = row < width && col <= row ?
        matrix_values[(first+row)*pitch+first+col] : 0.0f;
    if (col == 0 && row == 0) pivot_value = value;
    GroupMemoryBarrierWithGroupSync();
    for (uint k=0; k<width; ++k)
    {
        float pivot = pivot_value;
        if (!(asuint(pivot)>0u && asuint(pivot)<0x7f800000u))
        {
            if (lane.x == 0 && lane.y == 0) status[0] = first+k;
            return;
        }
        if (row < width && col == k && row >= k)
        {
            float root = sqrt(pivot);
            if (row == k) value = root;
            else
            {
                value /= root;
                column[row] = value;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (row < width && col <= row && col > k)
        {
            value -= column[row]*column[col];
            if (row == k+1 && col == row) pivot_value = value;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (row < width && col <= row)
        matrix_values[(first+row)*pitch+first+col] = value;
}

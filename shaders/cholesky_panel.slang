[[vk::binding(0, 0)]] RWStructuredBuffer<float> matrix_values : register(u0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> status : register(u1);
[[vk::push_constant]] cbuffer Parameters
{
    uint n, pitch, first, width;
};

groupshared float panel[16][16];
groupshared uint failed;

[shader("compute")]
[numthreads(16, 1, 1)]
void main(uint3 lane : SV_GroupThreadID)
{
    uint row = lane.x;
    if (status[0] != 0xffffffffu) return;
    if (row < width)
        for (uint j = 0; j <= row; ++j)
            panel[row][j] = matrix_values[(first + row)*pitch + first + j];
    GroupMemoryBarrierWithGroupSync();
    for (uint k = 0; k < width; ++k)
    {
        if (row == k)
        {
            float pivot = panel[k][k];
            failed = uint(!(asuint(pivot) > 0u && asuint(pivot) < 0x7f800000u));
            if (failed != 0) status[0] = first + k;
            else panel[k][k] = sqrt(pivot);
        }
        GroupMemoryBarrierWithGroupSync();
        if (failed != 0) return;
        if (row > k && row < width)
            panel[row][k] /= panel[k][k];
        GroupMemoryBarrierWithGroupSync();
        if (row > k && row < width)
            for (uint j = k+1; j <= row; ++j)
                panel[row][j] -= panel[row][k] * panel[j][k];
        GroupMemoryBarrierWithGroupSync();
    }
    if (row < width)
        for (uint j = 0; j <= row; ++j)
            matrix_values[(first + row)*pitch + first + j] = panel[row][j];
}

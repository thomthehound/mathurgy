[[vk::binding(0, 0)]] RWStructuredBuffer<float> matrix_values : register(u0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> status : register(u1);
[[vk::push_constant]] cbuffer Parameters
{
    uint n, pitch, first, width;
};

groupshared float panel[16][17];
groupshared uint failed;

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 lane : SV_GroupThreadID)
{
    uint row = lane.y, col = lane.x;
    if (status[0] != 0xffffffffu) return;
    bool lower = row < width && col <= row;
    if (lower) panel[row][col] = matrix_values[(first + row)*pitch + first + col];
    GroupMemoryBarrierWithGroupSync();
    for (uint k = 0; k < width; ++k)
    {
        if (row == k && col == k)
        {
            float pivot = panel[k][k];
            failed = uint(!(asuint(pivot) > 0u && asuint(pivot) < 0x7f800000u));
            if (failed != 0) status[0] = first + k;
            else panel[k][k] = sqrt(pivot);
        }
        GroupMemoryBarrierWithGroupSync();
        if (failed != 0) return;
        if (lower && row > k && col == k)
            panel[row][k] /= panel[k][k];
        GroupMemoryBarrierWithGroupSync();
        if (lower && col > k)
            panel[row][col] -= panel[row][k] * panel[col][k];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lower) matrix_values[(first + row)*pitch + first + col] = panel[row][col];
}

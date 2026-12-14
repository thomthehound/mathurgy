[[vk::binding(0, 0)]] RWStructuredBuffer<float> matrix_values : register(u0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> status : register(u1);
[[vk::push_constant]] cbuffer Parameters
{
    uint n, pitch, first, width;
};

// Each lower-triangular element stays in its owning lane's register.
// Only the current pivot and normalized column are shared.
groupshared float pivot_value;
groupshared float column[16];

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 lane : SV_GroupThreadID)
{
    uint row = lane.y, col = lane.x;
    if (status[0] != 0xffffffffu) return;
    bool lower = row < width && col <= row;
    float value = 0.0f;
    if (lower) value = matrix_values[(first + row)*pitch + first + col];
    if (row == 0 && col == 0) pivot_value = value;
    GroupMemoryBarrierWithGroupSync();
    for (uint k = 0; k < width; ++k)
    {
        float pivot = pivot_value;
        if (!(asuint(pivot) > 0u && asuint(pivot) < 0x7f800000u))
        {
            if (row == 0 && col == 0) status[0] = first + k;
            return;
        }
        if (lower && col == k)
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
        if (lower && col > k)
        {
            value -= column[row] * column[col];
            if (row == k+1 && col == row) pivot_value = value;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lower) matrix_values[(first + row)*pitch + first + col] = value;
}

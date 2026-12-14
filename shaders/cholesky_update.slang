[[vk::binding(0, 0)]] StructuredBuffer<uint> status : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<float> matrix_values : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint n, pitch, first, width;
};

groupshared float left_tile[16][16];
groupshared float right_tile[16][16];

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    if (group.y < group.x || status[0] != 0xffffffffu) return;
    uint row = first + width + group.y*16 + lane.y;
    uint col = first + width + group.x*16 + lane.x;
    left_tile[lane.y][lane.x] = row < n && lane.x < width ?
        matrix_values[row*pitch + first+lane.x] : 0.0f;
    right_tile[lane.x][lane.y] = col < n && lane.y < width ?
        matrix_values[col*pitch + first+lane.y] : 0.0f;
    GroupMemoryBarrierWithGroupSync();
    if (row >= n || col >= n || row < col) return;
    float sum = 0.0f;
    [unroll]
    for (uint j = 0; j < 16; ++j)
        sum += left_tile[lane.y][j] * right_tile[lane.x][j];
    matrix_values[row*pitch+col] -= sum;
}

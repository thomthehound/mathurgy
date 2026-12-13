[[vk::binding(0, 0)]] StructuredBuffer<uint> source_values : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> destination_values : register(u0);
[[vk::binding(2, 0)]] cbuffer Dimensions : register(b0)
{
    uint rows, cols, source_stride, destination_stride;
};

#ifdef MATHURGY_TRANSPOSE
groupshared uint tile[16][17];
[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint x = group.x * 16 + lane.x, y = group.y * 16 + lane.y;
    if (x < cols && y < rows) tile[lane.y][lane.x] = source_values[y * source_stride + x];
    GroupMemoryBarrierWithGroupSync();
    uint tx = group.y * 16 + lane.x, ty = group.x * 16 + lane.y;
    if (tx < rows && ty < cols)
        destination_values[ty * destination_stride + tx] = tile[lane.x][lane.y];
}
#else
[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x < cols && id.y < rows)
        destination_values[id.y * destination_stride + id.x] = source_values[id.y * source_stride + id.x];
}
#endif

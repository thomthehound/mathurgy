#ifdef MATHURGY_TRANSPOSE_64
#define MATRIX_ELEMENT uint2
#else
#define MATRIX_ELEMENT uint
#endif
[[vk::binding(0, 0)]] StructuredBuffer<MATRIX_ELEMENT> source_values : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<MATRIX_ELEMENT> destination_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint rows, cols, source_stride, destination_stride;
};

#ifdef MATHURGY_TRANSPOSE
groupshared MATRIX_ELEMENT tile[16][17];
[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint x = group.x * 16 + lane.x, y = group.y * 16 + lane.y;
#ifdef MATHURGY_TRANSPOSE_64
    uint source_row=group.z*rows, destination_row=group.z*cols;
#else
    const uint source_row=0u, destination_row=0u;
#endif
    if (x < cols && y < rows) tile[lane.y][lane.x] = source_values[(source_row+y)*source_stride+x];
    GroupMemoryBarrierWithGroupSync();
    uint tx = group.y * 16 + lane.x, ty = group.x * 16 + lane.y;
    if (tx < rows && ty < cols)
        destination_values[(destination_row+ty)*destination_stride+tx] = tile[lane.x][lane.y];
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

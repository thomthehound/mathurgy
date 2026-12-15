#include "spatial_boundary.slangh"

[[vk::binding(0, 0)]] StructuredBuffer<float> source : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<float> destination : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint ix, iy, ox, oy;
    uint input_row, input_plane, output_row, output_plane;
    uint origin_x, origin_y, periodic, padding;
};

[shader("compute")]
[numthreads(32,4,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x>=ox || id.y>=oy) return;
    int x=int(id.x)-int(origin_x),y=int(id.y)-int(origin_y);
    float value=0.0;
    if (sample_coordinate(x,ix,periodic&1) && sample_coordinate(y,iy,periodic&2))
        value=source[id.z*input_plane+uint(y)*input_row+uint(x)];
    destination[id.z*output_plane+id.y*output_row+id.x]=value;
}

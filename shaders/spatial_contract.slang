[[vk::binding(0, 0)]] StructuredBuffer<float> source : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float> weights : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float> destination : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint ix, iy, ox, oy;
    uint input_row, input_plane, output_row, output_plane;
    uint in_group, out_group, kx, ky;
    uint sx, sy, dx, dy;
    uint origin_x, origin_y, periodic, weight_row;
};

bool sample_coordinate(inout int p,uint extent,uint wrap)
{
    if (p>=0 && p<int(extent)) return true;
    if (wrap==0) return false;
    p%=int(extent);
    if (p<0) p+=int(extent);
    return true;
}

[shader("compute")]
[numthreads(32,4,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x>=ox || id.y>=oy) return;
    uint first_channel=(id.z/out_group)*in_group;
    float sum=0.0;
    for (uint c=0;c<in_group;++c)
        for (uint y=0;y<ky;++y)
        {
            int py=int(id.y*sy+y*dy)-int(origin_y);
            if (!sample_coordinate(py,iy,periodic&2)) continue;
            uint base=(first_channel+c)*input_plane+uint(py)*input_row;
            uint w=id.z*weight_row+(c*ky+y)*kx;
            for (uint x=0;x<kx;++x)
            {
                int px=int(id.x*sx+x*dx)-int(origin_x);
                if (sample_coordinate(px,ix,periodic&1))
                    sum+=weights[w+x]*source[base+uint(px)];
            }
        }
    destination[id.z*output_plane+id.y*output_row+id.x]=sum;
}

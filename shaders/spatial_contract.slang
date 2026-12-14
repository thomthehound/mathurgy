#ifdef MATHURGY_SPATIAL_INT8
[[vk::binding(0, 0)]] StructuredBuffer<uint> source : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> weights : register(t1);
#ifdef MATHURGY_SPATIAL_FUSED
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> destination : register(u0);
#include "requantize_i8.slangh"
#else
[[vk::binding(2, 0)]] RWStructuredBuffer<int> destination : register(u0);
#endif

int unpack_byte(uint word,uint index)
{
    return asint(word << (24-8*(index&3u))) >> 24;
}
#else
[[vk::binding(0, 0)]] StructuredBuffer<float> source : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float> weights : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float> destination : register(u0);
#endif
[[vk::push_constant]] cbuffer Parameters
{
    uint ix, iy, ox, oy;
    uint input_row, input_plane, output_row, output_plane;
    uint in_group, out_group, kx, ky;
    uint sx, sy, dx, dy;
    uint origin_x, origin_y, periodic, weight_row;
#ifdef MATHURGY_SPATIAL_FUSED
    uint multiplier, shift;
    int zero_point;
    uint max_product_input;
#endif
};

bool sample_coordinate(inout int p,uint extent,uint wrap)
{
    if (p>=0 && p<int(extent)) return true;
    if (wrap==0) return false;
    p%=int(extent);
    if (p<0) p+=int(extent);
    return true;
}

#ifdef MATHURGY_SPATIAL_TILED
groupshared float halo[6][34];

[shader("compute")]
[numthreads(32,4,1)]
void main(uint3 group : SV_GroupID,uint3 lane : SV_GroupThreadID)
{
    uint3 id=uint3(group.x*32+lane.x,group.y*4+lane.y,group.z);
    uint first_channel=(id.z/out_group)*in_group;
    float sum=0.0;
    for (uint c=0;c<in_group;++c)
    {
        for (uint t=lane.y*32+lane.x;t<204;t+=128)
        {
            int x=int(group.x*32+t%34)-int(origin_x);
            int y=int(group.y*4+t/34)-int(origin_y);
            float value=0.0;
            if (sample_coordinate(x,ix,periodic&1) && sample_coordinate(y,iy,periodic&2))
                value=source[(first_channel+c)*input_plane+uint(y)*input_row+uint(x)];
            halo[t/34][t%34]=value;
        }
        GroupMemoryBarrierWithGroupSync();
        uint w=id.z*weight_row+c*9;
        [unroll]
        for (uint y=0;y<3;++y)
            [unroll]
            for (uint x=0;x<3;++x)
                sum+=weights[w+y*3+x]*halo[lane.y+y][lane.x+x];
        GroupMemoryBarrierWithGroupSync();
    }
    if (id.x<ox && id.y<oy)
        destination[id.z*output_plane+id.y*output_row+id.x]=sum;
}
#else
#ifdef MATHURGY_SPATIAL_INT8
int contract_at(uint3 id)
#else
float contract_at(uint3 id)
#endif
{
    uint first_channel=(id.z/out_group)*in_group;
#ifdef MATHURGY_SPATIAL_INT8
    int sum=0;
#else
    float sum=0.0;
#endif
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
                {
                    uint a=base+uint(px),b=w+x;
#ifdef MATHURGY_SPATIAL_INT8
                    sum+=unpack_byte(source[a>>2],a)*unpack_byte(weights[b>>2],b);
#else
                    sum+=weights[b]*source[a];
#endif
                }
            }
        }
    return sum;
}

[shader("compute")]
[numthreads(32,4,1)]
void main(uint3 id : SV_DispatchThreadID)
{
#ifdef MATHURGY_SPATIAL_FUSED
    uint x=id.x*4;
    if (x>=ox || id.y>=oy) return;
    uint packed=0;
    [unroll]
    for (uint j=0;j<4;++j)
        if (x+j<ox)
            packed|=requantize(contract_at(uint3(x+j,id.y,id.z)),
                multiplier,shift,zero_point,max_product_input)<<(8*j);
    destination[id.z*output_plane+id.y*output_row+id.x]=packed;
#else
    if (id.x>=ox || id.y>=oy) return;
    destination[id.z*output_plane+id.y*output_row+id.x]=contract_at(id);
#endif
}
#endif

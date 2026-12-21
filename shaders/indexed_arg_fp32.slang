[[vk::binding(0, 0)]] StructuredBuffer<uint> values : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> offsets : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<uint> arguments : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> output_values : register(u0);
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> output_arguments : register(u1);
[[vk::push_constant]] cbuffer Dimensions
{
    uint operation, destinations, grid_width, padding;
};

uint ordered_key(uint bits)
{
    return bits ^ ((bits & 0x80000000u)!=0 ? 0xffffffffu : 0x80000000u);
}

uint2 combine(uint2 a, uint2 b)
{
    uint ka=ordered_key(a.x), kb=ordered_key(b.x);
    bool take_b=ka==kb ? b.y<a.y : (operation==1 ? kb<ka : kb>ka);
    return take_b ? b : a;
}

groupshared uint2 partial[128];

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint destination=group.x+group.y*grid_width;
    if (destination>=destinations) return;
    uint first=offsets[destination], last=offsets[destination+1];
    uint2 winner=uint2(operation==1 ? 0x7f800000u : 0xff800000u,0xffffffffu);
    if (first==last)
    {
        if (lane==0)
        {
            output_values[destination]=winner.x;
            output_arguments[destination]=winner.y;
        }
        return;
    }
    for (uint i=first+lane; i<last; i+=128)
    {
        uint arg=arguments[i];
#ifdef MATHURGY_INDEXED_FINISH
        winner=combine(winner,uint2(values[i],arg));
#else
        winner=combine(winner,uint2(values[arg],arg));
#endif
    }
    partial[lane]=winner;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride=64; stride>0; stride>>=1)
    {
        if (lane<stride) partial[lane]=combine(partial[lane],partial[lane+stride]);
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane==0)
    {
        output_values[destination]=partial[0].x;
        output_arguments[destination]=partial[0].y;
    }
}

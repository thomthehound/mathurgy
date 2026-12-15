#include "complex_arithmetic.slangh"

[[vk::binding(0, 0)]] StructuredBuffer<float2> source : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<float2> factor : register(u0);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> status : register(u1);
[[vk::push_constant]] cbuffer Parameters { uint n, input_pitch, factor_pitch, padding; };

groupshared float2 panel[32][33];
groupshared float root;

[shader("compute")]
[numthreads(128,1,1)]
void main(uint3 group : SV_GroupID,uint3 local : SV_GroupThreadID)
{
    uint lane=local.x;
    for (uint i=lane;i<n*n;i+=128)
    {
        uint r=i/n,c=i%n;
        if (r>=c)
        {
            float2 x=source[(group.x*n+r)*input_pitch+c];
            panel[r][c]=r==c?float2(x.x,0.0):x;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint k=0;k<n;++k)
    {
        float pivot=panel[k][k].x;
        uint bits=asuint(pivot);
        if (!(bits>0u && bits<0x7f800000u))
        {
            if (lane==0) status[group.x]=k;
            return;
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane==0)
        {
            root=sqrt(pivot);
            panel[k][k]=float2(root,0.0);
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane>k && lane<n) panel[lane][k]/=root;
        GroupMemoryBarrierWithGroupSync();
        for (uint i=lane;i<n*n;i+=128)
        {
            uint r=i/n,c=i%n;
            if (r>=c && c>k)
            {
                float2 y=panel[c][k];
                panel[r][c]-=complex_product(panel[r][k],float2(y.x,-y.y));
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    for (uint i=lane;i<n*n;i+=128)
    {
        uint r=i/n,c=i%n;
        if (r>=c) factor[(group.x*n+r)*factor_pitch+c]=panel[r][c];
    }
    if (lane==0) status[group.x]=0xffffffffu;
}

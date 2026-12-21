#include "complex_arithmetic.slangh"

[[vk::binding(0, 0)]] StructuredBuffer<float2> factor : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> status : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float2> vectors : register(u0);
[[vk::push_constant]] cbuffer Parameters { uint n, factor_pitch, vector_pitch, padding; };

groupshared float2 l[32][33], work[32][33];

[shader("compute")]
[numthreads(128,1,1)]
void main(uint3 group : SV_GroupID,uint3 local : SV_GroupThreadID)
{
    if (status[group.x]!=0xffffffffu) return;
    uint lane=local.x;
    for (uint i=lane;i<n*n;i+=128)
    {
        uint r=i/n,c=i%n;
        work[r][c]=vectors[(group.x*n+r)*vector_pitch+c];
        if (r>=c) l[r][c]=factor[(group.x*n+r)*factor_pitch+c];
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane<n)
        for (uint step=0;step<n;++step)
        {
            uint r=n-1-step;
            float2 x=work[r][lane];
            for (uint k=r+1;k<n;++k)
            {
                float2 y=l[k][r];
                x-=complex_product(float2(y.x,-y.y),work[k][lane]);
            }
            work[r][lane]=x/l[r][r].x;
        }
    GroupMemoryBarrierWithGroupSync();
    for (uint i=lane;i<n*n;i+=128)
        vectors[(group.x*n+i/n)*vector_pitch+i%n]=work[i/n][i%n];
}

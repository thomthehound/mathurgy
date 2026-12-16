#include "complex_arithmetic.slangh"

[[vk::binding(0, 0)]] StructuredBuffer<float2> source : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float2> factor : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<uint> status : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<float2> reduced : register(u0);
[[vk::push_constant]] cbuffer Parameters { uint n, input_pitch, factor_pitch, output_pitch; };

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
        float2 x=source[(group.x*n+max(r,c))*input_pitch+min(r,c)];
        work[r][c]=r==c?float2(x.x,0.0):r<c?float2(x.x,-x.y):x;
        if (r>=c) l[r][c]=factor[(group.x*n+r)*factor_pitch+c];
    }
    GroupMemoryBarrierWithGroupSync();
    // One lane per column for L Y = A.
    if (lane<n)
        for (uint r=0;r<n;++r)
        {
            float2 x=work[r][lane];
            for (uint k=0;k<r;++k) x-=complex_product(l[r][k],work[k][lane]);
            work[r][lane]=x/l[r][r].x;
        }
    GroupMemoryBarrierWithGroupSync();
    // One lane per row for C L^H = Y. Only the lower triangle is needed.
    if (lane<n)
        for (uint c=0;c<=lane;++c)
        {
            float2 x=work[lane][c];
            for (uint k=0;k<c;++k)
            {
                float2 y=l[c][k];
                x-=complex_product(work[lane][k],float2(y.x,-y.y));
            }
            x/=l[c][c].x;
            work[lane][c]=x;
            reduced[(group.x*n+lane)*output_pitch+c]=c==lane?float2(x.x,0.0):x;
        }
}

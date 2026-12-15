[[vk::binding(0, 0)]] StructuredBuffer<float> source : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<float> values : register(u0);
[[vk::binding(2, 0)]] RWStructuredBuffer<float> vectors : register(u1);
struct EigenStatus { uint converged, sweeps; float relative_offdiag; };
[[vk::binding(3, 0)]] RWStructuredBuffer<EigenStatus> status : register(u2);
[[vk::push_constant]] cbuffer Parameters
{
    uint n, input_pitch, value_pitch, vector_pitch;
    float tolerance;
    uint max_sweeps, pad0, pad1;
};

groupshared float a[32][33], v[32][33];
groupshared float2 partial[256];
groupshared float3 rotations[16];
groupshared uint order[32];
groupshared float peak, relative_offdiag;

// Round-robin perfect matching. Odd orders include one inactive dummy.
uint2 pivot_pair(uint p,uint round,uint extent)
{
    uint ring=extent-1;
    return p==0?uint2(ring,round):uint2((round+p)%ring,(round+ring-p)%ring);
}

void measure(uint lane,uint extent)
{
    float2 sums=0;
    for (uint i=lane;i<extent*extent;i+=256)
    {
        uint r=i/extent,c=i%extent;
        float x=a[r][c];
        sums.x+=x*x;
        if (r!=c) sums.y+=x*x;
    }
    partial[lane]=sums;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride=128;stride>0;stride>>=1)
    {
        if (lane<stride) partial[lane]+=partial[lane+stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane==0)
        relative_offdiag=partial[0].x==0.0?0.0:sqrt(partial[0].y/partial[0].x);
    GroupMemoryBarrierWithGroupSync();
}

[shader("compute")]
[numthreads(256,1,1)]
void main(uint3 group : SV_GroupID,uint3 local : SV_GroupThreadID)
{
    uint lane=local.x,extent=n+(n&1u),pairs=extent/2;
    uint input_base=group.x*n*input_pitch;
    float magnitude=0.0;
    for (uint i=lane;i<extent*extent;i+=256)
    {
        uint r=i/extent,c=i%extent;
        float x=0.0;
        if (r<n && c<n) x=source[input_base+max(r,c)*input_pitch+min(r,c)];
        a[r][c]=x;
        v[r][c]=r==c?1.0:0.0;
        magnitude=max(magnitude,abs(x));
    }
    partial[lane]=float2(magnitude,0.0);
    GroupMemoryBarrierWithGroupSync();
    for (uint stride=128;stride>0;stride>>=1)
    {
        if (lane<stride) partial[lane].x=max(partial[lane].x,partial[lane+stride].x);
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane==0) peak=partial[0].x;
    GroupMemoryBarrierWithGroupSync();
    if (peak!=0.0)
        for (uint i=lane;i<extent*extent;i+=256)
            a[i/extent][i%extent]/=peak;
    GroupMemoryBarrierWithGroupSync();
    measure(lane,extent);
    uint sweeps=0;
    while (relative_offdiag>tolerance && sweeps<max_sweeps)
    {
        for (uint round=0;round<extent-1;++round)
        {
            if (lane<pairs)
            {
                uint2 p=pivot_pair(lane,round,extent);
                float x=a[p.x][p.y],delta=(a[p.y][p.y]-a[p.x][p.x])*0.5;
                float t=0.0;
                if (p.x<n && p.y<n && x!=0.0)
                {
                    float scale=max(abs(delta),abs(x));
                    float d=delta/scale,b=x/scale;
                    float root=sqrt(d*d+b*b);
                    t=b/(d+(d>=0.0?root:-root));
                }
                float cosine=rsqrt(1.0+t*t);
                rotations[lane]=float3(cosine,t*cosine,t);
            }
            GroupMemoryBarrierWithGroupSync();
            // Each upper pair block has one owner. Transform all four
            // entries from the old matrix before publishing either triangle.
            uint ip=lane/pairs,jp=lane%pairs;
            bool active=ip<pairs && ip<=jp;
            uint2 p=uint2(0,0),q=uint2(0,0);
            float4 block=0;
            if (active)
            {
                p=pivot_pair(ip,round,extent); q=pivot_pair(jp,round,extent);
                float3 u=rotations[ip],w=rotations[jp];
                float x=a[p.x][q.x],y=a[p.x][q.y],z=a[p.y][q.x],h=a[p.y][q.y];
                if (ip==jp)
                    block=float4(x-u.z*y,0.0,0.0,h+u.z*y);
                else
                {
                    float r0=u.x*x-u.y*z,r1=u.x*y-u.y*h;
                    float r2=u.y*x+u.x*z,r3=u.y*y+u.x*h;
                    block=float4(w.x*r0-w.y*r1,w.y*r0+w.x*r1,
                                 w.x*r2-w.y*r3,w.y*r2+w.x*r3);
                }
            }
            GroupMemoryBarrierWithGroupSync();
            if (active)
            {
                a[p.x][q.x]=block.x; a[p.x][q.y]=block.y;
                a[p.y][q.x]=block.z; a[p.y][q.y]=block.w;
                if (ip!=jp)
                {
                    a[q.x][p.x]=block.x; a[q.y][p.x]=block.y;
                    a[q.x][p.y]=block.z; a[q.y][p.y]=block.w;
                }
            }
            for (uint i=lane;i<n*pairs;i+=256)
            {
                uint r=i/pairs,k=i%pairs;
                uint2 p=pivot_pair(k,round,extent);
                float2 cs=rotations[k].xy;
                float x=v[r][p.x],y=v[r][p.y];
                v[r][p.x]=cs.x*x-cs.y*y;
                v[r][p.y]=cs.y*x+cs.x*y;
            }
            GroupMemoryBarrierWithGroupSync();
        }
        ++sweeps;
        measure(lane,extent);
    }
    // Rank diagonal entries with a deterministic index tie-break.
    if (lane<n)
    {
        uint rank=0;
        float x=a[lane][lane];
        for (uint i=0;i<n;++i)
            if (a[i][i]<x || (a[i][i]==x && i<lane)) ++rank;
        order[rank]=lane;
        values[group.x*value_pitch+rank]=x*peak;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint i=lane;i<n*n;i+=256)
        vectors[(group.x*n+i/n)*vector_pitch+i%n]=v[i/n][order[i%n]];
    if (lane==0)
    {
        EigenStatus result;
        result.converged=uint(relative_offdiag<=tolerance);
        result.sweeps=sweeps;
        result.relative_offdiag=relative_offdiag;
        status[group.x]=result;
    }
}

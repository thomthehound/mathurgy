#ifdef MATHURGY_HERMITIAN
#include "complex_arithmetic.slangh"
typedef float2 Element;
typedef float4 Rotation;

Element conjugate(Element x) { return float2(x.x,-x.y); }
float diagonal(Element x) { return x.x; }
Element real_element(float x) { return float2(x,0.0); }
float component_peak(Element x) { return max(abs(x.x),abs(x.y)); }
float norm_squared(Element x) { return dot(x,x); }
#else
typedef float Element;
typedef float3 Rotation;

Element conjugate(Element x) { return x; }
float diagonal(Element x) { return x; }
Element real_element(float x) { return x; }
float component_peak(Element x) { return abs(x); }
float norm_squared(Element x) { return x*x; }
#endif

[[vk::binding(0, 0)]] StructuredBuffer<Element> source : register(t0);
struct EigenStatus { uint converged, sweeps; float relative_offdiag; };
#ifdef MATHURGY_METRIC_GATE
[[vk::binding(1, 0)]] StructuredBuffer<uint> metric_status : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float> values : register(u0);
[[vk::binding(3, 0)]] RWStructuredBuffer<Element> vectors : register(u1);
[[vk::binding(4, 0)]] RWStructuredBuffer<EigenStatus> status : register(u2);
#else
[[vk::binding(1, 0)]] RWStructuredBuffer<float> values : register(u0);
[[vk::binding(2, 0)]] RWStructuredBuffer<Element> vectors : register(u1);
[[vk::binding(3, 0)]] RWStructuredBuffer<EigenStatus> status : register(u2);
#endif
[[vk::push_constant]] cbuffer Parameters
{
    uint n, input_pitch, value_pitch, vector_pitch;
    float tolerance;
    uint max_sweeps, pad0, pad1;
};

groupshared Element a[32][33], v[32][33];
groupshared float2 partial[256];
groupshared Rotation rotations[16];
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
        float square=norm_squared(a[r][c]);
        sums.x+=square;
        if (r!=c) sums.y+=square;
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
#ifdef MATHURGY_METRIC_GATE
    if (metric_status[group.x]!=0xffffffffu)
    {
        if (lane==0)
        {
            EigenStatus result;
            result.converged=0;
            result.sweeps=0;
            result.relative_offdiag=asfloat(0x7f800000u);
            status[group.x]=result;
        }
        return;
    }
#endif
    uint input_base=group.x*n*input_pitch;
    float magnitude=0.0;
    for (uint i=lane;i<extent*extent;i+=256)
    {
        uint r=i/extent,c=i%extent;
        Element x=real_element(0.0);
        if (r<n && c<n)
        {
            x=source[input_base+max(r,c)*input_pitch+min(r,c)];
            if (r==c) x=real_element(diagonal(x));
            else if (r<c) x=conjugate(x);
        }
        a[r][c]=x;
        v[r][c]=real_element(r==c?1.0:0.0);
        magnitude=max(magnitude,component_peak(x));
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
                Element x=a[p.x][p.y];
                float delta=(diagonal(a[p.y][p.y])-diagonal(a[p.x][p.x]))*0.5;
#ifdef MATHURGY_HERMITIAN
                // G = [c s; -conj(s) c], s carries the phase of A[p,q].
                float magnitude_x=component_peak(x);
                float2 phase=float2(1.0,0.0);
                float coupling=0.0;
                if (magnitude_x!=0.0)
                {
                    float2 scaled=x/magnitude_x;
                    float length_x=sqrt(dot(scaled,scaled));
                    phase=scaled/length_x;
                    coupling=magnitude_x*length_x;
                }
#else
                float coupling=x;
#endif
                float t=0.0;
                if (p.x<n && p.y<n && coupling!=0.0)
                {
                    float scale=max(abs(delta),abs(coupling));
                    float d=delta/scale,b=coupling/scale;
                    float root=sqrt(d*d+b*b);
                    t=b/(d+(d>=0.0?root:-root));
                }
                float cosine=rsqrt(1.0+t*t);
#ifdef MATHURGY_HERMITIAN
                rotations[lane]=float4(cosine,t*cosine*phase,t*coupling);
#else
                rotations[lane]=float3(cosine,t*cosine,t);
#endif
            }
            GroupMemoryBarrierWithGroupSync();
            // Each upper pair block has one owner. Transform all four
            // entries from the old matrix before publishing either triangle.
            uint ip=lane/pairs,jp=lane%pairs;
            bool active=ip<pairs && ip<=jp;
            uint2 p=uint2(0,0),q=uint2(0,0);
            Element b00=real_element(0.0),b01=real_element(0.0);
            Element b10=real_element(0.0),b11=real_element(0.0);
            if (active)
            {
                p=pivot_pair(ip,round,extent); q=pivot_pair(jp,round,extent);
                Rotation u=rotations[ip],w=rotations[jp];
                Element x=a[p.x][q.x],y=a[p.x][q.y],z=a[p.y][q.x],h=a[p.y][q.y];
                if (ip==jp)
                {
#ifdef MATHURGY_HERMITIAN
                    b00=real_element(diagonal(x)-u.w);
                    b11=real_element(diagonal(h)+u.w);
#else
                    b00=x-u.z*y;
                    b11=h+u.z*y;
#endif
                }
                else
                {
#ifdef MATHURGY_HERMITIAN
                    float2 us=u.yz,ws=w.yz;
                    Element r0=u.x*x-complex_product(us,z),r1=u.x*y-complex_product(us,h);
                    Element r2=complex_product(conjugate(us),x)+u.x*z;
                    Element r3=complex_product(conjugate(us),y)+u.x*h;
                    b00=w.x*r0-complex_product(conjugate(ws),r1);
                    b01=complex_product(ws,r0)+w.x*r1;
                    b10=w.x*r2-complex_product(conjugate(ws),r3);
                    b11=complex_product(ws,r2)+w.x*r3;
#else
                    Element r0=u.x*x-u.y*z,r1=u.x*y-u.y*h;
                    Element r2=u.y*x+u.x*z,r3=u.y*y+u.x*h;
                    b00=w.x*r0-w.y*r1; b01=w.y*r0+w.x*r1;
                    b10=w.x*r2-w.y*r3; b11=w.y*r2+w.x*r3;
#endif
                }
            }
            GroupMemoryBarrierWithGroupSync();
            if (active)
            {
                a[p.x][q.x]=b00; a[p.x][q.y]=b01;
                a[p.y][q.x]=b10; a[p.y][q.y]=b11;
                if (ip!=jp)
                {
                    a[q.x][p.x]=conjugate(b00); a[q.y][p.x]=conjugate(b01);
                    a[q.x][p.y]=conjugate(b10); a[q.y][p.y]=conjugate(b11);
                }
            }
            for (uint i=lane;i<n*pairs;i+=256)
            {
                uint r=i/pairs,k=i%pairs;
                uint2 p=pivot_pair(k,round,extent);
                Rotation cs=rotations[k];
                Element x=v[r][p.x],y=v[r][p.y];
#ifdef MATHURGY_HERMITIAN
                v[r][p.x]=cs.x*x-complex_product(conjugate(cs.yz),y);
                v[r][p.y]=complex_product(cs.yz,x)+cs.x*y;
#else
                v[r][p.x]=cs.x*x-cs.y*y;
                v[r][p.y]=cs.y*x+cs.x*y;
#endif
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
        float x=diagonal(a[lane][lane]);
        for (uint i=0;i<n;++i)
            if (diagonal(a[i][i])<x || (diagonal(a[i][i])==x && i<lane)) ++rank;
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

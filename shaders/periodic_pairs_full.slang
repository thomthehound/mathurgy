[[vk::binding(0, 0)]] StructuredBuffer<float> positions : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> keys : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<uint> incidence : register(t2);
[[vk::binding(3, 0)]] StructuredBuffer<uint> offsets : register(t3);
#ifdef MATHURGY_PAIR_COUNT
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> counts : register(u0);
#elif defined(MATHURGY_PAIR_EMIT)
[[vk::binding(4, 0)]] StructuredBuffer<uint> prefixes : register(t4);
[[vk::binding(5, 0)]] StructuredBuffer<uint> total : register(t5);
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> endpoints : register(u0);
#else
[[vk::binding(4, 0)]] RWStructuredBuffer<float> output_values : register(u0);
#endif
[[vk::push_constant]] cbuffer Dimensions
{
    uint count, input_pitch, output_pitch, nx;
    uint ny, nz;
    float lx, ly;
    float lz, cutoff2, stiffness;
    uint padding;
};

float3 position(uint i)
{
    uint base=i*input_pitch;
    return float3(positions[base],positions[base+1],positions[base+2]);
}

#include "periodic_pair_math.slangh"

#ifdef MATHURGY_PAIR_PARALLEL
groupshared float4 partial_force_energy[128];
groupshared float3 partial_diagonal[128], partial_off_diagonal[128];
#endif

[shader("compute")]
#ifdef MATHURGY_PAIR_PARALLEL
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint slot=(group.x+group.y*256)*4+lane/32;
    uint lane_in_row=lane%32;
    uint stride=32;
    uint i=0;
#else
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint slot=id.x;
    if (slot>=count) return;
    uint lane_in_row=0, stride=1;
    uint i=incidence[slot];
#endif
#ifdef MATHURGY_PAIR_EMIT
    if (total[0]>output_pitch) return;
    uint cursor=prefixes[slot];
#elif defined(MATHURGY_PAIR_COUNT)
    uint cursor=0;
#endif
#if !defined(MATHURGY_PAIR_COUNT) && !defined(MATHURGY_PAIR_EMIT)
    float3 force=float3(0.0f);
    float energy=0.0f;
    float3 diagonal=float3(0.0f), off_diagonal=float3(0.0f);
#endif
#ifdef MATHURGY_PAIR_PARALLEL
    if (slot<count)
    {
        i=incidence[slot];
#endif
    uint cell=keys[slot];
    uint3 dims=uint3(nx,ny,nz);
    uint3 center=uint3(cell%nx,(cell/nx)%ny,cell/(nx*ny));
    uint3 first=(center+dims-1u)%dims;
    // A singleton axis contributes one cell, a two-cell axis two.
    // Do not visit wrapped aliases of the same cell.
    uint3 extent=min(dims,uint3(3u));
    float3 a=position(i);
    for (uint iz=0; iz<extent.z; ++iz)
    for (uint iy=0; iy<extent.y; ++iy)
    for (uint ix=0; ix<extent.x; ++ix)
    {
        uint3 c=(first+uint3(ix,iy,iz))%dims;
        uint neighbor=c.x+nx*(c.y+ny*c.z);
        for (uint j=offsets[neighbor]+lane_in_row; j<offsets[neighbor+1]; j+=stride)
        {
            uint other=incidence[j];
#if defined(MATHURGY_PAIR_COUNT) || defined(MATHURGY_PAIR_EMIT)
            if (other<=i) continue;
#else
            if (other==i) continue;
#endif
            float3 b=position(other);
            float3 delta=float3(minimum_image(a.x,b.x)*lx,
                                minimum_image(a.y,b.y)*ly,
                                minimum_image(a.z,b.z)*lz);
            precise float h=cutoff2-dot(delta,delta);
            if (h<=0.0f) continue;
#ifdef MATHURGY_PAIR_COUNT
            ++cursor;
#elif defined(MATHURGY_PAIR_EMIT)
            endpoints[2*cursor]=i;
            endpoints[2*cursor+1]=other;
            ++cursor;
#else
            float3 f=(2.0f*stiffness*h)*delta;
            force+=f;
            energy+=0.25f*stiffness*h*h;
            diagonal+=0.5f*delta*f;
            off_diagonal+=0.5f*float3(delta.x*f.y,delta.x*f.z,delta.y*f.z);
#endif
        }
    }
#ifdef MATHURGY_PAIR_PARALLEL
    }
    partial_force_energy[lane]=float4(force,energy);
    partial_diagonal[lane]=diagonal;
    partial_off_diagonal[lane]=off_diagonal;
    GroupMemoryBarrierWithGroupSync();
    for (uint step=16;step>0;step>>=1)
    {
        if (lane_in_row<step)
        {
            partial_force_energy[lane]+=partial_force_energy[lane+step];
            partial_diagonal[lane]+=partial_diagonal[lane+step];
            partial_off_diagonal[lane]+=partial_off_diagonal[lane+step];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (slot>=count || lane_in_row!=0) return;
    force=partial_force_energy[lane].xyz;
    energy=partial_force_energy[lane].w;
    diagonal=partial_diagonal[lane];
    off_diagonal=partial_off_diagonal[lane];
#endif
#ifdef MATHURGY_PAIR_COUNT
    counts[slot]=cursor;
#elif !defined(MATHURGY_PAIR_EMIT)
    uint base=i*output_pitch;
    output_values[base]=force.x;
    output_values[base+1]=force.y;
    output_values[base+2]=force.z;
    output_values[base+3]=energy;
    output_values[base+4]=diagonal.x;
    output_values[base+5]=diagonal.y;
    output_values[base+6]=diagonal.z;
    output_values[base+7]=off_diagonal.x;
    output_values[base+8]=off_diagonal.y;
    output_values[base+9]=off_diagonal.z;
#endif
}

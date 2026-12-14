StructuredBuffer<uint> offsets : register(t0);
StructuredBuffer<uint> columns : register(t1);
StructuredBuffer<float> coefficients : register(t2);
StructuredBuffer<float> vector_values : register(t3);
RWStructuredBuffer<float> product : register(u0);
globallycoherent RWStructuredBuffer<float> dot_partials : register(u1);
RWStructuredBuffer<uint> state : register(u2);
RWStructuredBuffer<uint> update_args : register(u3);
globallycoherent RWStructuredBuffer<uint> arrivals : register(u4);
cbuffer Parameters : register(b0) { uint rows, tiles, padding0, padding1; };
groupshared uint last_group;

bool publish_partial(uint group, uint lane, float sum)
{
    if (lane == 0)
    {
        dot_partials[group]=sum;
        DeviceMemoryBarrier();
        uint previous;
        InterlockedAdd(arrivals[0],1u,previous);
        last_group=uint(previous+1==tiles);
    }
    GroupMemoryBarrierWithGroupSync();
    if (last_group==0) return false;
    DeviceMemoryBarrier();
    return true;
}
void reset_arrivals()
{
    uint previous;
    InterlockedExchange(arrivals[0],0u,previous);
}

#include "curvature_shared.h"
[numthreads(128,1,1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    curvature(group.x,lane);
}

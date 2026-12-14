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
#include "curvature_shared.h"
[numthreads(128,1,1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    curvature(group.x,lane);
}

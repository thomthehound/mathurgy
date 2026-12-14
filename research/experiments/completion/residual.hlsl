StructuredBuffer<float> direction : register(t0);
#ifdef MATHURGY_PRECONDITIONED
StructuredBuffer<float> inverse_diagonal : register(t1);
RWStructuredBuffer<float> solution : register(u0);
RWStructuredBuffer<float> residual : register(u1);
RWStructuredBuffer<float> product : register(u2);
globallycoherent RWStructuredBuffer<float> residual_partials : register(u3);
globallycoherent RWStructuredBuffer<float> rho_partials : register(u4);
globallycoherent RWStructuredBuffer<uint> state : register(u5);
RWStructuredBuffer<uint> update_args : register(u6);
globallycoherent RWStructuredBuffer<uint> arrivals : register(u7);
#else
StructuredBuffer<float> product : register(t1);
RWStructuredBuffer<float> solution : register(u0);
RWStructuredBuffer<float> residual : register(u1);
globallycoherent RWStructuredBuffer<float> residual_partials : register(u2);
globallycoherent RWStructuredBuffer<uint> state : register(u3);
RWStructuredBuffer<uint> update_args : register(u4);
globallycoherent RWStructuredBuffer<uint> arrivals : register(u5);
#endif
cbuffer Parameters : register(b0) { uint count, tiles; float tolerance_squared; uint padding; };
#include "residual_shared.h"
[numthreads(128,1,1)]
void main(uint3 group : SV_GroupID,uint lane : SV_GroupIndex)
{
    residual_step(group.x,lane);
}

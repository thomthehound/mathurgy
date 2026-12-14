StructuredBuffer<uint> values : register(t0);
globallycoherent RWStructuredBuffer<uint> completed : register(u0);
cbuffer Parameters : register(b0) { uint count, groups, unused0, unused1; };
groupshared uint partial[128];

[numthreads(128,1,1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint i = group.x*256+lane;
    uint sum = 0;
    if (i < count) sum = values[i];
    if (i+128 < count) sum += values[i+128];
    partial[lane] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride=64; stride>0; stride>>=1)
    {
        if (lane < stride) partial[lane] += partial[lane+stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane != 0) return;
    completed[2+group.x] = partial[0];
    DeviceMemoryBarrier();
    uint previous;
    InterlockedAdd(completed[0],1,previous);
    if (previous+1 != groups) return;
    DeviceMemoryBarrier();
    uint total = 0;
    for (uint g=0; g<groups; ++g) total += completed[2+g];
    completed[1] = total;
    InterlockedExchange(completed[0],0,previous);
}

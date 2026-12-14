StructuredBuffer<uint> values : register(t0);
globallycoherent RWStructuredBuffer<uint> completed : register(u0);
cbuffer Parameters : register(b0) { uint count, groups, parallel_gather, unused; };
groupshared uint partial[128];
groupshared uint last_group;

void reduce_group(uint sum, uint lane)
{
    partial[lane] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride=64; stride>0; stride>>=1)
    {
        if (lane < stride) partial[lane] += partial[lane+stride];
        GroupMemoryBarrierWithGroupSync();
    }
}

[numthreads(128,1,1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint i = group.x*256+lane;
    uint sum = 0;
    if (i < count) sum = values[i];
    if (i+128 < count) sum += values[i+128];
    reduce_group(sum,lane);
    if (lane == 0)
    {
        completed[2+group.x] = partial[0];
        DeviceMemoryBarrier();
        uint previous;
        InterlockedAdd(completed[0],1,previous);
        last_group = uint(previous+1 == groups);
        if (parallel_gather == 0 && last_group != 0)
        {
            DeviceMemoryBarrier();
            uint total = 0;
            for (uint g=0; g<groups; ++g) total += completed[2+g];
            completed[1] = total;
            InterlockedExchange(completed[0],0,previous);
        }
    }
    if (parallel_gather == 0) return;
    GroupMemoryBarrierWithGroupSync();
    if (last_group == 0) return;
    DeviceMemoryBarrier();
    sum = 0;
    for (uint g=lane; g<groups; g+=128) sum += completed[2+g];
    reduce_group(sum,lane);
    if (lane == 0)
    {
        completed[1] = partial[0];
        uint previous;
        InterlockedExchange(completed[0],0,previous);
    }
}

[[vk::binding(0, 0)]] StructuredBuffer<uint> intervals : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<float> probabilities : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint cols, pitch;
    float scale;
    uint padding;
};

groupshared float partial[128];

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID,uint lane : SV_GroupIndex)
{
    uint row=group.x, base=row*pitch;
    uint first=intervals[2*row], last=intervals[2*row+1];
    if (first==last)
    {
        for (uint c=lane;c<cols;c+=128) probabilities[base+c]=0.0f;
        return;
    }
    float peak=asfloat(0xff7fffffu);
    for (uint c=first+lane;c<last;c+=128)
        peak=max(peak,scale*probabilities[base+c]);
    partial[lane]=peak;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride=64;stride>0;stride>>=1)
    {
        if (lane<stride) partial[lane]=max(partial[lane],partial[lane+stride]);
        GroupMemoryBarrierWithGroupSync();
    }
    peak=partial[0];
    GroupMemoryBarrierWithGroupSync();
    float total=0.0f;
    for (uint c=first+lane;c<last;c+=128)
    {
        float weight=exp(scale*probabilities[base+c]-peak);
        probabilities[base+c]=weight;
        total+=weight;
    }
    partial[lane]=total;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride=64;stride>0;stride>>=1)
    {
        if (lane<stride) partial[lane]+=partial[lane+stride];
        GroupMemoryBarrierWithGroupSync();
    }
    float inv=1.0f/partial[0];
    for (uint c=first+lane;c<last;c+=128) probabilities[base+c]*=inv;
    for (uint c=lane;c<first;c+=128) probabilities[base+c]=0.0f;
    for (uint c=last+lane;c<cols;c+=128) probabilities[base+c]=0.0f;
}

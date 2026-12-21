[[vk::binding(0, 0)]] StructuredBuffer<float> partials : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> intervals : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float> output_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint channels, partitions, partial_pitch, output_pitch;
};

groupshared float weights[256];

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID,uint lane : SV_GroupIndex)
{
    uint row=group.x, channel=group.y*128+lane;
    uint count=(intervals[2*row+1]-intervals[2*row]+255)/256;
    uint first=row*partitions;
    if (lane==0 && count!=0)
    {
        float peak=asfloat(0xff7fffffu);
        for (uint i=0;i<count;++i)
            peak=max(peak,partials[(first+i)*partial_pitch+channels]);
        float total=0.0f;
        for (uint i=0;i<count;++i)
        {
            uint base=(first+i)*partial_pitch+channels;
            float w=partials[base+1]*exp(partials[base]-peak);
            weights[i]=w;
            total+=w;
        }
        float inv=1.0f/total;
        for (uint i=0;i<count;++i) weights[i]*=inv;
    }
    GroupMemoryBarrierWithGroupSync();
    if (channel<channels)
    {
        float result=0.0f;
        for (uint i=0;i<count;++i)
            result+=weights[i]*partials[(first+i)*partial_pitch+channel];
        output_values[row*output_pitch+channel]=result;
    }
}

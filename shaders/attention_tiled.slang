[[vk::binding(0, 0)]] StructuredBuffer<float> queries : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float> keys : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<float> values : register(t2);
[[vk::binding(3, 0)]] StructuredBuffer<uint> intervals : register(t3);
[[vk::binding(4, 0)]] RWStructuredBuffer<float> output_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint width, channels, query_pitch, key_pitch;
    uint value_pitch, output_pitch;
    float scale;
    uint partitions;
};

groupshared float partial[128], weights[32];

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID,uint lane : SV_GroupIndex)
{
    uint row=group.x, channel=group.y*128+lane;
    uint first=intervals[2*row], last=intervals[2*row+1];
#ifdef MATHURGY_ATTENTION_PARTIALS
    first+=group.z*256;
    if (first>=last) return;
    last=min(last,first+256);
#endif
    float peak=asfloat(0xff7fffffu), total=0.0f, result=0.0f;
    for (uint base=first;base<last;base+=32)
    {
        uint key=base+lane/4, component=lane%4;
        float dot_value=0.0f;
        if (key<last)
            for (uint c=component;c<width;c+=4)
                dot_value+=queries[row*query_pitch+c]*keys[key*key_pitch+c];
        partial[lane]=dot_value;
        GroupMemoryBarrierWithGroupSync();
        if (lane<32)
            weights[lane]=base+lane<last?
                scale*((partial[4*lane]+partial[4*lane+1])+
                       (partial[4*lane+2]+partial[4*lane+3])):asfloat(0xff7fffffu);
        GroupMemoryBarrierWithGroupSync();

        if (lane<32) partial[lane]=weights[lane];
        GroupMemoryBarrierWithGroupSync();
        for (uint stride=16;stride>0;stride>>=1)
        {
            if (lane<stride) partial[lane]=max(partial[lane],partial[lane+stride]);
            GroupMemoryBarrierWithGroupSync();
        }
        float next_peak=max(peak,partial[0]);
        float old_weight=total*exp(peak-next_peak);
        GroupMemoryBarrierWithGroupSync();
        if (lane<32)
        {
            float w=base+lane<last?exp(weights[lane]-next_peak):0.0f;
            weights[lane]=w;
            partial[lane]=w;
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint stride=16;stride>0;stride>>=1)
        {
            if (lane<stride) partial[lane]+=partial[lane+stride];
            GroupMemoryBarrierWithGroupSync();
        }
        total=old_weight+partial[0];
        peak=next_peak;
        float inv=1.0f/total;
        if (lane<32) weights[lane]*=inv;
        GroupMemoryBarrierWithGroupSync();
        if (channel<channels)
        {
            result*=old_weight*inv;
            for (uint j=0;j<min(32u,last-base);++j)
                result+=weights[j]*values[(base+j)*value_pitch+channel];
        }
        GroupMemoryBarrierWithGroupSync();
    }
#ifdef MATHURGY_ATTENTION_PARTIALS
    uint dst=(row*partitions+group.z)*output_pitch;
    if (channel<channels) output_values[dst+channel]=result;
    if (group.y==0 && lane==0)
    {
        output_values[dst+channels]=peak;
        output_values[dst+channels+1]=total;
    }
#else
    if (channel<channels) output_values[row*output_pitch+channel]=result;
#endif
}

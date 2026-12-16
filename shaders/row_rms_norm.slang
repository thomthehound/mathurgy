[[vk::binding(0, 0)]] StructuredBuffer<float> input_values : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float> gamma : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float> output_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint cols, input_pitch, output_pitch;
    float root_epsilon;
};
groupshared float partial[128];

[shader("compute")]
[numthreads(128,1,1)]
void main(uint3 group : SV_GroupID,uint lane : SV_GroupIndex)
{
    uint row=group.x;
    float peak=root_epsilon;
    for (uint c=lane;c<cols;c+=128) peak=max(peak,abs(input_values[row*input_pitch+c]));
    partial[lane]=peak;
    GroupMemoryBarrierWithGroupSync();
    for (uint step=64;step>0;step>>=1)
    {
        if (lane<step) partial[lane]=max(partial[lane],partial[lane+step]);
        GroupMemoryBarrierWithGroupSync();
    }
    peak=partial[0];
    GroupMemoryBarrierWithGroupSync();
    float squares=0.0f;
    for (uint c=lane;c<cols;c+=128)
    {
        float x=input_values[row*input_pitch+c]/peak;
        squares+=x*x;
    }
    partial[lane]=squares;
    GroupMemoryBarrierWithGroupSync();
    for (uint step=64;step>0;step>>=1)
    {
        if (lane<step) partial[lane]+=partial[lane+step];
        GroupMemoryBarrierWithGroupSync();
    }
    float ratio=root_epsilon/peak;
    float inv=rsqrt(partial[0]/float(cols)+ratio*ratio);
    for (uint c=lane;c<cols;c+=128)
        output_values[row*output_pitch+c]=(input_values[row*input_pitch+c]/peak*inv)*gamma[c];
}

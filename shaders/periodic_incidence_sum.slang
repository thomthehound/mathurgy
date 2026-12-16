[[vk::binding(0, 0)]] StructuredBuffer<float> values : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> offsets : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<uint> incidence : register(t2);
[[vk::binding(3, 0)]] StructuredBuffer<uint> total : register(t3);
[[vk::binding(4, 0)]] RWStructuredBuffer<float> output_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint rows, capacity, output_pitch, padding;
};
groupshared float partial[128];

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint count=total[0], row=group.x+group.z*256, col=group.y*4+lane%4;
    if (count>capacity || row>=rows) return;
    uint first=offsets[row], last=row+1<rows?offsets[row+1]:2*count;
    float sum=0.0f;
    if (col<10)
        for (uint i=first+lane/4;i<last;i+=32)
        {
            uint entry=incidence[i];
            float v=values[(entry>>1)*10+col];
            sum+=(col<3 && (entry&1u)!=0u)?-v:v;
        }
    partial[lane]=sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride=64;stride>=4;stride>>=1)
    {
        if (lane<stride) partial[lane]+=partial[lane+stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane<4 && col<10) output_values[row*output_pitch+col]=partial[lane];
}

[[vk::binding(0, 0)]] StructuredBuffer<float> values : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> offsets : register(t1);
#ifdef MATHURGY_INDEXED_FINISH
[[vk::binding(2, 0)]] RWStructuredBuffer<float> output_values : register(u0);
#else
[[vk::binding(2, 0)]] StructuredBuffer<uint> incidence : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<float> output_values : register(u0);
#endif
[[vk::push_constant]] cbuffer Dimensions
{
    uint rows, cols, input_pitch, output_pitch;
};

groupshared float partial[128];

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint row=group.x+group.z*256, col=group.y*4+lane%4;
    if (row>=rows) return;
    uint first=offsets[row], last=offsets[row+1];
    if (first==last)
    {
        if (lane<4 && col<cols) output_values[row*output_pitch+col]=0.0f;
        return;
    }
    float sum=0.0f;
    if (col<cols)
        for (uint i=first+lane/4; i<last; i+=32)
        {
#ifdef MATHURGY_INDEXED_FINISH
            uint source=i;
#else
            uint source=incidence[i];
#endif
            sum+=values[source*input_pitch+col];
        }
    partial[lane]=sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride=64; stride>=4; stride>>=1)
    {
        if (lane<stride) partial[lane]+=partial[lane+stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane<4 && col<cols) output_values[row*output_pitch+col]=partial[lane];
}

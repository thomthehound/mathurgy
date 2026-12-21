[[vk::binding(0, 0)]] StructuredBuffer<uint> offsets : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> columns : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<float> coefficients : register(t2);
[[vk::binding(3, 0)]] StructuredBuffer<float> rhs : register(t3);
[[vk::binding(4, 0)]] RWStructuredBuffer<float> destination : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint rhs_cols, rhs_pitch, output_pitch, block_height;
    uint block_width, padding0, padding1, padding2;
};

[shader("compute")]
[numthreads(32,4,1)]
void main(uint3 group : SV_GroupID,uint3 lane : SV_GroupThreadID)
{
    uint col=group.x*32+lane.x, row=group.z*4+lane.y;
    if (col>=rhs_cols || row>=block_height) return;
    float sum=0.0;
    for (uint block=offsets[group.y];block<offsets[group.y+1];++block)
    {
        uint a=(block*block_height+row)*block_width;
        uint b=columns[block]*block_width;
        for (uint k=0;k<block_width;++k)
            sum+=coefficients[a+k]*rhs[(b+k)*rhs_pitch+col];
    }
    destination[(group.y*block_height+row)*output_pitch+col]=sum;
}

[[vk::binding(0, 0)]] StructuredBuffer<uint> metadata : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> columns : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<float> coefficients : register(t2);
[[vk::binding(3, 0)]] StructuredBuffer<float> vector_values : register(t3);
[[vk::binding(4, 0)]] RWStructuredBuffer<float> output_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint rows, padding0, padding1, padding2;
};

[shader("compute")]
[numthreads(128,1,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint row=id.x;
    if (row>=rows) return;
    uint slice=row/32, width=min(32u,rows-slice*32);
    uint start=metadata[rows+slice]+row%32;
    uint length=metadata[row];
    float sum=0.0f;
    for (uint j=0;j<length;++j)
    {
        uint i=start+j*width;
        sum+=coefficients[i]*vector_values[columns[i]];
    }
    output_values[row]=sum;
}

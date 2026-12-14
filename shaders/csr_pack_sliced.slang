[[vk::binding(0, 0)]] StructuredBuffer<uint> metadata : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> source_offsets : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<uint> source_values : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> packed_values : register(u0);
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
    uint length=metadata[row], first=source_offsets[row];
    for (uint j=0;j<length;++j)
        packed_values[start+j*width]=source_values[first+j];
}

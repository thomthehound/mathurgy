[[vk::binding(0, 0)]] StructuredBuffer<float> source : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float> basis : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float> destination : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint nx, ny, nz, axis;
    uint input_row, input_plane, output_row, output_plane;
    uint inner, basis_row, padding0, padding1;
};

[shader("compute")]
[numthreads(32,4,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x>=nx || id.y>=ny) return;
    uint3 q=id;
    uint j=q[axis];
    q[axis]=0;
    uint stride=axis==0?1:axis==1?input_row:input_plane;
    uint first=q.z*input_plane+q.y*input_row+q.x;
    float sum=0.0;
    for (uint i=0;i<inner;++i)
        sum+=basis[j*basis_row+i]*source[first+i*stride];
    destination[id.z*output_plane+id.y*output_row+id.x]=sum;
}

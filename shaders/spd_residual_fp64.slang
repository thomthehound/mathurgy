[[vk::binding(0, 0)]] StructuredBuffer<float> matrix_values : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<double> rhs : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<double> solution : register(t2);
[[vk::binding(3, 0)]] StructuredBuffer<uint> status : register(t3);
[[vk::binding(4, 0)]] RWStructuredBuffer<float> correction : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint rows,cols,matrix_pitch,rhs_pitch;
    uint solution_pitch,correction_pitch,pad0,pad1;
};

[shader("compute")]
[numthreads(32,4,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x>=cols || id.y>=rows || status[0]!=0xffffffffu) return;
    double r=rhs[id.y*rhs_pitch+id.x];
    for (uint k=0;k<rows;++k)
        r-=double(matrix_values[max(id.y,k)*matrix_pitch+min(id.y,k)])*solution[k*solution_pitch+id.x];
    correction[id.y*correction_pitch+id.x]=float(r);
}

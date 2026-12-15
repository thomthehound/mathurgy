[[vk::binding(0, 0)]] StructuredBuffer<float> correction : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> status : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<double> solution : register(u0);
[[vk::push_constant]] cbuffer Parameters { uint rows,cols,solution_pitch,correction_pitch; };

[shader("compute")]
[numthreads(32,4,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x>=cols || id.y>=rows || status[0]!=0xffffffffu) return;
    solution[id.y*solution_pitch+id.x]+=double(correction[id.y*correction_pitch+id.x]);
}

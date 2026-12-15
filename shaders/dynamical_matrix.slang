[[vk::binding(0, 0)]] StructuredBuffer<float> force : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float2> phases : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<float> weights : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<float2> output : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint n, translations, force_pitch, phase_pitch;
    uint output_pitch, padding0, padding1, padding2;
};

[shader("compute")]
[numthreads(16,8,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.y>=n || id.x>id.y) return;
    float2 sum=0.0;
    for (uint r=0;r<translations;++r)
        sum+=force[(r*n+id.y)*force_pitch+id.x]*phases[id.z*phase_pitch+r];
    sum*=weights[id.y]*weights[id.x];
    if (id.y==id.x) sum.y=0.0;
    output[(id.z*n+id.y)*output_pitch+id.x]=sum;
}

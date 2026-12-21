[[vk::binding(0, 0)]] StructuredBuffer<float> step : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> status : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float> parameters : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint count;
    float alpha;
    uint padding0, padding1;
};

[shader("compute")]
[numthreads(256,1,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x>=count || status[0]!=0xffffffffu) return;
    parameters[id.x]+=alpha*step[id.x];
}

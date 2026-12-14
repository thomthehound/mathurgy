[[vk::binding(0, 0)]] StructuredBuffer<float> x : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float> y : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<float> z : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<float> output_values : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint count;
    float alpha, beta;
    uint padding;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= count) return;
    float sum = alpha * x[id.x] + beta * y[id.x];
    output_values[id.x] = sum + z[id.x];
}

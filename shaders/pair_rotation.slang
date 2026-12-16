[[vk::binding(0, 0)]] StructuredBuffer<float> input_values : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float> coefficients : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float> output_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint cols, input_pitch, coefficient_pitch, output_pitch;
};

[shader("compute")]
[numthreads(128,1,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint c=2*id.x;
    if (c>=cols) return;
    uint src=id.y*input_pitch+c, coeff=id.y*coefficient_pitch+c, dst=id.y*output_pitch+c;
    float x=input_values[src],y=input_values[src+1];
    float a=coefficients[coeff],b=coefficients[coeff+1];
    output_values[dst]=a*x-b*y;
    output_values[dst+1]=b*x+a*y;
}

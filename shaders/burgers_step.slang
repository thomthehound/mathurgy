[[vk::binding(0, 0)]] StructuredBuffer<float> input_values : register(t0);
#ifdef MATHURGY_BURGERS_UPDATE
[[vk::binding(1, 0)]] StructuredBuffer<float> flux_values : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float> output_values : register(u0);
#else
[[vk::binding(1, 0)]] RWStructuredBuffer<float> output_values : register(u0);
#endif
[[vk::push_constant]] cbuffer Dimensions
{
    uint count;
    float dt_over_dx, speed;
    uint padding;
};

float interface_flux(float a,float b)
{
    precise float f=0.25f*(a*a+b*b)-0.5f*speed*(b-a);
    return f;
}

[shader("compute")]
[numthreads(256,1,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint i=id.x;
    if (i>=count) return;
#ifdef MATHURGY_BURGERS_FLUX
    uint right=i+1==count?0:i+1;
    output_values[i]=interface_flux(input_values[i],input_values[right]);
#else
    uint left=i==0?count-1:i-1;
    float u=input_values[i];
#ifdef MATHURGY_BURGERS_UPDATE
    float outgoing=flux_values[i], incoming=flux_values[left];
#else
    uint right=i+1==count?0:i+1;
    float outgoing=interface_flux(u,input_values[right]);
    float incoming=interface_flux(input_values[left],u);
#endif
    output_values[i]=u-dt_over_dx*(outgoing-incoming);
#endif
}

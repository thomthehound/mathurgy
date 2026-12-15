[[vk::binding(0, 0)]] StructuredBuffer<float> times : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float> parameters : register(t1);
#ifdef MATHURGY_DECAY_JVP
[[vk::binding(2, 0)]] StructuredBuffer<float> direction : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<float> action : register(u0);
#else
[[vk::binding(2, 0)]] StructuredBuffer<float> observations : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<float> residual : register(u0);
[[vk::binding(4, 0)]] RWStructuredBuffer<float> jacobian : register(u1);
#endif
[[vk::push_constant]] cbuffer Dimensions
{
    uint count, jacobian_pitch, padding0, padding1;
};

[shader("compute")]
[numthreads(256,1,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint i=id.x;
    if (i>=count) return;
    float t=times[i],a=parameters[0],b=parameters[1];
    float e=exp(-b*t);
    float3 j=float3(e,-(a*t)*e,1.0f);
#ifdef MATHURGY_DECAY_JVP
    action[i]=dot(j,float3(direction[0],direction[1],direction[2]));
#else
    residual[i]=a*e+parameters[2]-observations[i];
    uint base=i*jacobian_pitch;
    jacobian[base]=j.x;
    jacobian[base+1]=j.y;
    jacobian[base+2]=j.z;
#endif
}

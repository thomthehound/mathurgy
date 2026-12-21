[[vk::binding(0, 0)]] StructuredBuffer<float> forces : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float> inverse_masses : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<float> velocities : register(u0);
#ifndef MATHURGY_KICK_ONLY
[[vk::binding(3, 0)]] RWStructuredBuffer<float> positions : register(u1);
#endif
[[vk::push_constant]] cbuffer Dimensions
{
    uint count, velocity_pitch, force_pitch;
    float half_dt;
#ifndef MATHURGY_KICK_ONLY
    uint position_pitch;
    float dx, dy, dz;
#endif
};

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x>=count) return;
    uint vbase=id.x*velocity_pitch, fbase=id.x*force_pitch;
    float scale=half_dt*inverse_masses[id.x];
#ifndef MATHURGY_KICK_ONLY
    uint pbase=id.x*position_pitch;
    float3 drift=float3(dx,dy,dz);
#endif
    [unroll]
    for (uint c=0;c<3;++c)
    {
        float v=velocities[vbase+c]+scale*forces[fbase+c];
        velocities[vbase+c]=v;
#ifndef MATHURGY_KICK_ONLY
        precise float x=positions[pbase+c]+drift[c]*v;
        float wrapped=x-floor(x);
        // Rounding immediately below the seam can produce 1.0;
        // zero is its canonical periodic representative.
        positions[pbase+c]=wrapped>=1.0f?0.0f:wrapped;
#endif
    }
}

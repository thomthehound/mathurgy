[[vk::binding(0, 0)]] StructuredBuffer<float> matrix_values : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<float> coefficients : register(t1);
#ifdef MATHURGY_QR_SOLVE
[[vk::binding(2, 0)]] StructuredBuffer<uint> status : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<float> rhs : register(u0);
#else
[[vk::binding(2, 0)]] RWStructuredBuffer<float> rhs : register(u0);
#endif
[[vk::push_constant]] cbuffer Parameters
{
    uint rows, cols, pitch, tau_pitch;
    uint rhs_pitch, transposed, pad0, pad1;
};

groupshared float partial[128];

[shader("compute")]
[numthreads(128,1,1)]
void main(uint3 group : SV_GroupID,uint3 local : SV_GroupThreadID)
{
#ifdef MATHURGY_QR_SOLVE
    if (status[group.y]!=0xffffffffu) return;
#endif
    uint lane=local.x, row=group.y*rows+lane;
    float value=lane<rows?rhs[row*rhs_pitch+group.x]:0.0;
    for (uint step=0;step<cols;++step)
    {
        uint k=transposed!=0?step:cols-1-step;
        float tau=coefficients[group.y*tau_pitch+k];
        float v=0.0;
        if (lane==k) v=1.0;
        else if (lane>k && lane<rows) v=matrix_values[row*pitch+k];
        partial[lane]=v*value;
        GroupMemoryBarrierWithGroupSync();
        for (uint stride=64;stride>0;stride>>=1)
        {
            if (lane<stride) partial[lane]+=partial[lane+stride];
            GroupMemoryBarrierWithGroupSync();
        }
        float dot=partial[0]*tau;
        GroupMemoryBarrierWithGroupSync();
        value-=v*dot;
    }
#ifdef MATHURGY_QR_SOLVE
    for (uint step=0;step<cols;++step)
    {
        uint k=cols-1-step;
        if (lane==k)
        {
            value/=matrix_values[row*pitch+k];
            partial[0]=value;
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane<k) value-=matrix_values[row*pitch+k]*partial[0];
        GroupMemoryBarrierWithGroupSync();
    }
#endif
    if (lane<rows) rhs[row*rhs_pitch+group.x]=value;
}

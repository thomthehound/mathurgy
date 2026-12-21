[[vk::binding(0, 0)]] RWStructuredBuffer<float> matrix_values : register(u0);
[[vk::binding(1, 0)]] RWStructuredBuffer<float> coefficients : register(u1);
[[vk::push_constant]] cbuffer Parameters
{
    uint rows, cols, pitch, tau_pitch;
};

// Padding avoids a power-of-two bank stride during column operations.
groupshared float panel[128][33];
groupshared float partial[128];
groupshared float scale, beta, divisor, tau;

[shader("compute")]
[numthreads(128,1,1)]
void main(uint3 group : SV_GroupID,uint3 local : SV_GroupThreadID)
{
    uint lane=local.x, base=group.x*rows*pitch;
    for (uint i=lane;i<rows*cols;i+=128)
        panel[i/cols][i%cols]=matrix_values[base+(i/cols)*pitch+i%cols];
    GroupMemoryBarrierWithGroupSync();
    for (uint k=0;k<cols;++k)
    {
        float x=lane>=k && lane<rows?panel[lane][k]:0.0;
        partial[lane]=abs(x);
        GroupMemoryBarrierWithGroupSync();
        for (uint step=64;step>0;step>>=1)
        {
            if (lane<step) partial[lane]=max(partial[lane],partial[lane+step]);
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane==0) scale=partial[0];
        GroupMemoryBarrierWithGroupSync();
        if (scale==0.0)
        {
            if (lane==0) coefficients[group.x*tau_pitch+k]=0.0;
            continue;
        }
        // Scale the norm and reflector denominator before squaring.
        float scaled=x/scale;
        partial[lane]=scaled*scaled;
        GroupMemoryBarrierWithGroupSync();
        for (uint step=64;step>0;step>>=1)
        {
            if (lane<step) partial[lane]+=partial[lane+step];
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane==0)
        {
            float alpha=panel[k][k]/scale;
            beta=alpha>=0.0?-sqrt(partial[0]):sqrt(partial[0]);
            divisor=alpha-beta;
            tau=(beta-alpha)/beta;
            coefficients[group.x*tau_pitch+k]=tau;
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane>k && lane<rows) panel[lane][k]=scaled/divisor;
        if (lane==k) panel[k][k]=beta*scale;
        GroupMemoryBarrierWithGroupSync();
        // Each active lane owns one trailing column. Reflector tails
        // are read-only throughout the update.
        if (lane>k && lane<cols)
        {
            float dot=panel[k][lane];
            for (uint r=k+1;r<rows;++r) dot+=panel[r][k]*panel[r][lane];
            dot*=tau;
            panel[k][lane]-=dot;
            for (uint r=k+1;r<rows;++r) panel[r][lane]-=panel[r][k]*dot;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    for (uint i=lane;i<rows*cols;i+=128)
        matrix_values[base+(i/cols)*pitch+i%cols]=panel[i/cols][i%cols];
}

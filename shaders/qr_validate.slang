[[vk::binding(0, 0)]] StructuredBuffer<float> matrix_values : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> status : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint rows, cols, pitch, batches;
    float relative_cutoff;
    uint pad0, pad1, pad2;
};

[shader("compute")]
[numthreads(128,1,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x>=batches) return;
    uint base=id.x*rows*pitch;
    float peak=0.0;
    for (uint k=0;k<cols;++k)
    {
        uint bits=asuint(matrix_values[base+k*pitch+k])&0x7fffffffu;
        if (bits<0x7f800000u) peak=max(peak,asfloat(bits));
    }
    float cutoff=relative_cutoff*peak;
    uint rejected=0xffffffffu;
    for (uint k=0;k<cols;++k)
    {
        uint bits=asuint(matrix_values[base+k*pitch+k])&0x7fffffffu;
        if (bits==0u || bits>=0x7f800000u || asfloat(bits)<=cutoff)
        {
            rejected=k;
            break;
        }
    }
    status[id.x]=rejected;
}

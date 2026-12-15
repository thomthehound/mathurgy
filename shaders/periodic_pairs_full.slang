[[vk::binding(0, 0)]] StructuredBuffer<float> positions : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> keys : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<uint> incidence : register(t2);
[[vk::binding(3, 0)]] StructuredBuffer<uint> offsets : register(t3);
[[vk::binding(4, 0)]] RWStructuredBuffer<float> output_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint count, input_pitch, output_pitch, nx;
    uint ny, nz;
    float lx, ly;
    float lz, cutoff2, stiffness;
    uint padding;
};

float3 position(uint i)
{
    uint base=i*input_pitch;
    return float3(positions[base],positions[base+1],positions[base+2]);
}

float minimum_image(float a, float b)
{
    float d=a-b;
    // Subtract across the nearer periodic boundary without cancellation
    // against a rounded difference close to one.
    if (d>0.5f) return (a-1.0f)-b;
    if (d< -0.5f) return a-(b-1.0f);
    return d;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x>=count) return;
    uint i=incidence[id.x], cell=keys[id.x];
    uint3 dims=uint3(nx,ny,nz);
    uint3 center=uint3(cell%nx,(cell/nx)%ny,cell/(nx*ny));
    uint3 first=(center+dims-1u)%dims;
    // A singleton axis contributes one cell, a two-cell axis two.
    // Do not visit wrapped aliases of the same cell.
    uint3 extent=min(dims,uint3(3u));
    float3 a=position(i), force=float3(0.0f);
    float energy=0.0f;
    float3 diagonal=float3(0.0f), off_diagonal=float3(0.0f);
    for (uint iz=0; iz<extent.z; ++iz)
    for (uint iy=0; iy<extent.y; ++iy)
    for (uint ix=0; ix<extent.x; ++ix)
    {
        uint3 c=(first+uint3(ix,iy,iz))%dims;
        uint neighbor=c.x+nx*(c.y+ny*c.z);
        for (uint j=offsets[neighbor]; j<offsets[neighbor+1]; ++j)
        {
            uint other=incidence[j];
            if (other==i) continue;
            float3 b=position(other);
            float3 delta=float3(minimum_image(a.x,b.x)*lx,
                                minimum_image(a.y,b.y)*ly,
                                minimum_image(a.z,b.z)*lz);
            float h=cutoff2-dot(delta,delta);
            if (h<=0.0f) continue;
            float3 f=(2.0f*stiffness*h)*delta;
            force+=f;
            energy+=0.25f*stiffness*h*h;
            diagonal+=0.5f*delta*f;
            off_diagonal+=0.5f*float3(delta.x*f.y,delta.x*f.z,delta.y*f.z);
        }
    }
    uint base=i*output_pitch;
    output_values[base]=force.x;
    output_values[base+1]=force.y;
    output_values[base+2]=force.z;
    output_values[base+3]=energy;
    output_values[base+4]=diagonal.x;
    output_values[base+5]=diagonal.y;
    output_values[base+6]=diagonal.z;
    output_values[base+7]=off_diagonal.x;
    output_values[base+8]=off_diagonal.y;
    output_values[base+9]=off_diagonal.z;
}

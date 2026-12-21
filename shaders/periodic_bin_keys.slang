[[vk::binding(0, 0)]] StructuredBuffer<uint> positions : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> keys : register(u0);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> indices : register(u1);
[[vk::push_constant]] cbuffer Dimensions
{
    uint count, pitch, nx, ny;
    uint nz, padding0, padding1, padding2;
};

// For wrapped binary32 x and n <= 65535, the 24-bit significand times
// n needs at most 40 bits. Retain the upper product after a 16-bit split;
// the remaining right shift is at least eight bits. No FP rounding or
// optional 64-bit integer capability affects cell membership.
uint cell_coordinate(uint bits, uint n)
{
    uint exponent=(bits>>23)&255u;
    if (exponent<=110u) return 0;
    uint significand=(bits&0x007fffffu)|0x00800000u;
    uint low=(significand&0xffffu)*n;
    uint high=(significand>>16)*n+(low>>16);
    return high>>(134u-exponent);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x>=count) return;
    uint base=id.x*pitch;
    uint x=cell_coordinate(positions[base],nx);
    uint y=cell_coordinate(positions[base+1],ny);
    uint z=cell_coordinate(positions[base+2],nz);
    keys[id.x]=x+nx*(y+ny*z);
    indices[id.x]=id.x;
}

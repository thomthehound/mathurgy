[[vk::binding(0, 0)]] StructuredBuffer<float> source : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<float> destination : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint nx, ny, nz, periodic;
    uint input_row, input_plane, output_row, output_plane;
    float wx, wy, wz;
    uint padding;
};

float axis_difference(uint i, uint coordinate, uint extent, uint stride, uint wrap, float center)
{
    float left=0.0, right=0.0;
    if (coordinate!=0) left=source[i-stride];
    else if (wrap!=0) left=source[i+(extent-1)*stride];
    if (coordinate+1<extent) right=source[i+stride];
    else if (wrap!=0) right=source[i-(extent-1)*stride];
    return (center-left)+(center-right);
}

[shader("compute")]
#if defined(MATHURGY_LINEAR_FIELD)
[numthreads(128,1,1)]
void main(uint3 thread : SV_DispatchThreadID)
{
    if (thread.x>=nx*ny*nz) return;
    uint row=thread.x/nx;
    uint3 id=uint3(thread.x%nx,row%ny,row/ny);
#else
[numthreads(32,4,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x>=nx || id.y>=ny) return;
#endif
    uint i=id.z*input_plane+id.y*input_row+id.x;
    float center=source[i];
    float v=0.0;
    if (wx!=0.0) v+=wx*axis_difference(i,id.x,nx,1,periodic&1,center);
    if (wy!=0.0) v+=wy*axis_difference(i,id.y,ny,input_row,periodic&2,center);
    if (wz!=0.0) v+=wz*axis_difference(i,id.z,nz,input_plane,periodic&4,center);
#ifdef MATHURGY_DIFFUSION_STEP
    destination[id.z*output_plane+id.y*output_row+id.x]=center-v;
#else
    destination[id.z*output_plane+id.y*output_row+id.x]=v;
#endif
}

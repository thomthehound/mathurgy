#ifdef MATHURGY_COMPLEX_FP64
typedef double2 Element;
Element product(Element a,Element b)
{
    return double2(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);
}
Element operand(Element a,uint adjoint)
{
    if (adjoint!=0) a.y=-a.y;
    return a;
}
#else
typedef double Element;
Element product(Element a,Element b) { return a*b; }
Element operand(Element a,uint adjoint) { return a; }
#endif

[[vk::binding(0, 0)]] StructuredBuffer<Element> a : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<Element> b : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<Element> c : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint rows, cols, inner, a_row;
    uint a_col, b_row, b_col, c_row;
    uint conjugate_a, conjugate_b, padding0, padding1;
};

groupshared Element tile_a[16][17],tile_b[16][17];

[shader("compute")]
[numthreads(16,16,1)]
void main(uint3 group : SV_GroupID,uint3 lane : SV_GroupThreadID)
{
    uint row=group.y*16+lane.y,col=group.x*16+lane.x;
    Element sum=0;
    for (uint base=0;base<inner;base+=16)
    {
        uint ar=lane.y,ak=lane.x,bk=lane.y,bc=lane.x;
        if (a_row==1) { ar=lane.x; ak=lane.y; }
        if (b_row==1) { bk=lane.x; bc=lane.y; }
        uint r=group.y*16+ar,k=base+ak,j=base+bk,s=group.x*16+bc;
        Element x=0,y=0;
        if (r<rows && k<inner) x=operand(a[r*a_row+k*a_col],conjugate_a);
        if (j<inner && s<cols) y=operand(b[j*b_row+s*b_col],conjugate_b);
        tile_a[ar][ak]=x;
        tile_b[bk][bc]=y;
        GroupMemoryBarrierWithGroupSync();
        [unroll]
        for (uint i=0;i<16;++i)
            sum+=product(tile_a[lane.y][i],tile_b[i][lane.x]);
        GroupMemoryBarrierWithGroupSync();
    }
    if (row<rows && col<cols) c[row*c_row+col]=sum;
}

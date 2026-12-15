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
#elif defined(MATHURGY_COMPENSATED)
typedef float Element;
Element operand(Element a,uint adjoint) { return a; }

// Split binary32 significands into two parts of at most 12 bits each.
// Four exact component products recover the rounding error of a*b.
void accumulate(inout float sum,inout float correction,float a,float b)
{
    float ah=asfloat(asuint(a)&0xfffff000u),bh=asfloat(asuint(b)&0xfffff000u);
    float al=a-ah,bl=b-bh;
    float p=a*b;
    float error=((ah*bh-p)+ah*bl+al*bh)+al*bl;
    float next=sum+p;
    float z=next-sum;
    float addition_error=(sum-(next-z))+(p-z);
    correction+=addition_error+error;
    sum=next;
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
#ifdef MATHURGY_COMPENSATED
    float correction=0.0;
#endif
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
#ifdef MATHURGY_COMPENSATED
            accumulate(sum,correction,tile_a[lane.y][i],tile_b[i][lane.x]);
#else
            sum+=product(tile_a[lane.y][i],tile_b[i][lane.x]);
#endif
        GroupMemoryBarrierWithGroupSync();
    }
    if (row<rows && col<cols)
#ifdef MATHURGY_COMPENSATED
        c[row*c_row+col]=sum+correction;
#else
        c[row*c_row+col]=sum;
#endif
}

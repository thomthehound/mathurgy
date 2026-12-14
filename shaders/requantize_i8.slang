[[vk::binding(0, 0)]] StructuredBuffer<int> source : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> destination : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint nx, ny, input_row, input_plane;
    uint output_row, output_plane, multiplier, shift;
    int zero_point;
    uint max_product_input, words, padding;
};

uint requantize(int v)
{
    uint magnitude=v<0?0u-asuint(v):asuint(v);
    // An overflowing product divided by at most 2^24 is >= 256:
    // either sign must saturate even after the largest zero-point offset.
    uint q=255;
    if (magnitude<=max_product_input)
    {
        uint product=magnitude*multiplier;
        q=product>>shift;
        if (shift!=0)
        {
            uint midpoint=1u<<(shift-1);
            uint remainder=product&((midpoint<<1)-1u);
            q+=uint(remainder>midpoint || (remainder==midpoint && (q&1u)!=0));
        }
        q=min(q,255u);
    }
    int result=(v<0?-int(q):int(q))+zero_point;
    return asuint(clamp(result,-128,127))&255u;
}

[shader("compute")]
[numthreads(32,4,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x>=words || id.y>=ny) return;
    uint x=id.x*4;
    uint base=id.z*input_plane+id.y*input_row+x;
    uint packed=0;
    [unroll]
    for (uint j=0;j<4;++j)
        if (x+j<nx) packed|=requantize(source[base+j])<<(8*j);
    destination[id.z*output_plane+id.y*output_row+id.x]=packed;
}

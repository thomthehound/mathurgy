[[vk::binding(0, 0)]] StructuredBuffer<int> source : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> destination : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint nx, ny, input_row, input_plane;
    uint output_row, output_plane, multiplier, shift;
    int zero_point;
    uint max_product_input, words, padding;
};

#include "requantize_i8.slangh"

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
        if (x+j<nx) packed|=requantize(source[base+j],multiplier,shift,zero_point,max_product_input)<<(8*j);
    destination[id.z*output_plane+id.y*output_row+id.x]=packed;
}

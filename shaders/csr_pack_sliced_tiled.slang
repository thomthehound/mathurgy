[[vk::binding(0, 0)]] StructuredBuffer<uint> metadata : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> source_offsets : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<uint> source_values : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> packed_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint rows, slots, padding0, padding1;
};

// Load row-major tiles and write entry-major tiles. The extra column
// separates shared-memory banks during the transposed access.
groupshared uint tile[32][9];

[shader("compute")]
[numthreads(128,1,1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint slice=group.x, first_row=slice*32;
    uint width=min(32u,rows-first_row);
    uint start=metadata[rows+slice];
    uint end=slots;
    if (first_row+32<rows) end=metadata[rows+slice+1];
    uint depth=(end-start)/width;
    uint load_row=lane/8, load_entry=lane%8;
    uint store_row=lane%32, store_entry=lane/32;
    for (uint base=0;base<depth;base+=8)
    {
        for (uint part=0;part<2;++part)
        {
            uint r=load_row+16*part, j=base+load_entry;
            if (r<width)
                if (j<metadata[first_row+r])
                    tile[r][load_entry]=source_values[source_offsets[first_row+r]+j];
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint part=0;part<2;++part)
        {
            uint entry=store_entry+4*part, j=base+entry;
            if (store_row<width)
                if (j<metadata[first_row+store_row])
                    packed_values[start+j*width+store_row]=tile[store_row][entry];
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

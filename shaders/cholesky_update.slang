[[vk::binding(0, 0)]] StructuredBuffer<uint> status : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<float> matrix_values : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint n, pitch, first, width;
};

#ifdef MATHURGY_CHOLESKY_WIDE
static const uint panel_extent = 32;
#else
static const uint panel_extent = 16;
#endif

groupshared float tile[64][panel_extent+1];

float panel_value(uint row, uint k)
{
    return row < n && k < width ? matrix_values[row*pitch + first+k] : 0.0f;
}

void subtract_update(uint row, uint col, float sum)
{
    if (row < n && col < n && row >= col)
        matrix_values[row*pitch+col] -= sum;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    if (status[0] != 0xffffffffu) return;
    uint tiles = (n-first-width+31)/32;
    // Pair a top triangular tile row with its reflected bottom row.
    uint tile_row = group.y, tile_col = group.x;
    if (tile_col > tile_row)
    {
        tile_row = tiles-1-group.y;
        if (tile_row == group.y) return;
        tile_col = group.x-group.y-1;
    }
    uint row = first+width+tile_row*32+lane.y;
    uint col = first+width+tile_col*32+lane.x;
    uint load_col = first+width+tile_col*32+lane.y;
    const uint right = tile_row == tile_col ? 0u : 32u;
    [unroll]
    for (uint block=0; block<panel_extent/16; ++block)
    {
        uint k = lane.x+16*block;
        tile[lane.y][k] = panel_value(row,k);
        tile[lane.y+16][k] = panel_value(row+16,k);
        if (right != 0)
        {
            tile[right+lane.y][k] = panel_value(load_col,k);
            tile[right+lane.y+16][k] = panel_value(load_col+16,k);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    float s00=0, s01=0, s10=0, s11=0;
    [unroll]
    for (uint k=0; k<panel_extent; ++k)
    {
        float a0=tile[lane.y][k], a1=tile[lane.y+16][k];
        float b0=tile[right+lane.x][k], b1=tile[right+lane.x+16][k];
        s00+=a0*b0; s01+=a0*b1;
        s10+=a1*b0; s11+=a1*b1;
    }
    subtract_update(row,col,s00);
    subtract_update(row,col+16,s01);
    subtract_update(row+16,col,s10);
    subtract_update(row+16,col+16,s11);
}

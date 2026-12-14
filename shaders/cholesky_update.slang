[[vk::binding(0, 0)]] StructuredBuffer<uint> status : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<float> matrix_values : register(u0);
[[vk::push_constant]] cbuffer Parameters
{
    uint n, pitch, first, width;
};

groupshared float left_tile[32][17];
groupshared float right_tile[32][17];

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
    left_tile[lane.y][lane.x] = panel_value(row,lane.x);
    left_tile[lane.y+16][lane.x] = panel_value(row+16,lane.x);
    const bool diagonal = tile_row == tile_col;
    if (!diagonal)
    {
        right_tile[lane.y][lane.x] = panel_value(load_col,lane.x);
        right_tile[lane.y+16][lane.x] = panel_value(load_col+16,lane.x);
    }
    GroupMemoryBarrierWithGroupSync();

    float s00=0, s01=0, s10=0, s11=0;
    [unroll]
    for (uint k=0; k<16; ++k)
    {
        float a0=left_tile[lane.y][k], a1=left_tile[lane.y+16][k];
        float b0=diagonal ? left_tile[lane.x][k] : right_tile[lane.x][k];
        float b1=diagonal ? left_tile[lane.x+16][k] : right_tile[lane.x+16][k];
        s00+=a0*b0; s01+=a0*b1;
        s10+=a1*b0; s11+=a1*b1;
    }
    subtract_update(row,col,s00);
    subtract_update(row,col+16,s01);
    subtract_update(row+16,col,s10);
    subtract_update(row+16,col+16,s11);
}

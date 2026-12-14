[[vk::binding(0, 0)]] RWStructuredBuffer<uint> output_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint count, value, columns, pitch;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint tile = group.x + group.y * 512;
    if (tile >= (count - 1) / 256 + 1) return;
    uint i = tile * 256 + lane.x;
    if (i < count)
    {
        uint index = i;
        if (columns != 0) index = (i / columns) * pitch + i % columns;
        output_values[index] = value;
    }
}

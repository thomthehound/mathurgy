[[vk::binding(0, 0)]] StructuredBuffer<uint> sorted_rows : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> offsets : register(u0);
[[vk::push_constant]] cbuffer Dimensions : register(b0)
{
    uint rows, entries, padding0, padding1;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x > rows) return;
    uint first = 0, last = entries;
    while (first < last)
    {
        uint middle = first + (last - first) / 2;
        if (sorted_rows[middle] < id.x) first = middle + 1;
        else last = middle;
    }
    offsets[id.x] = first;
}

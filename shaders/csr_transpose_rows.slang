[[vk::binding(0, 0)]] StructuredBuffer<uint> offsets : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> permutation : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> columns : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint rows, entries, padding0, padding1;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= entries) return;
    uint entry = permutation[id.x];
    // Upper bound of entry in the source row starts, excluding the end sentinel.
    uint lo = 0, hi = rows;
    while (lo < hi)
    {
        uint mid = lo + (hi - lo) / 2;
        if (offsets[mid] <= entry) lo = mid + 1;
        else hi = mid;
    }
    columns[id.x] = lo - 1;
}

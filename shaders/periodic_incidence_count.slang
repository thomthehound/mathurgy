[[vk::binding(0, 0)]] StructuredBuffer<uint> endpoints : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> total : register(t1);
#ifdef MATHURGY_INCIDENCE_SCATTER
[[vk::binding(2, 0)]] StructuredBuffer<uint> offsets : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> cursors : register(u0);
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> incidence : register(u1);
#else
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> cursors : register(u0);
#endif
[[vk::push_constant]] cbuffer Dimensions
{
    uint capacity, grid_width, padding0, padding1;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint count=total[0];
    if (count>capacity) return;
    uint pair=(group.x+group.y*grid_width)*256+lane;
    if (pair>=count) return;
    [unroll]
    for (uint side=0;side<2;++side)
    {
        uint entry=2*pair+side, destination=endpoints[entry];
#ifdef MATHURGY_INCIDENCE_SCATTER
        uint slot;
        InterlockedAdd(cursors[destination],1u,slot);
        incidence[offsets[destination]+slot]=entry;
#else
        InterlockedAdd(cursors[destination],1u);
#endif
    }
}

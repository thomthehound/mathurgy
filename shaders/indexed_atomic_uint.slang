[[vk::binding(0, 0)]] StructuredBuffer<uint> keys : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> values : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> output_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint count, operation, padding0, padding1;
};

void publish(uint key, uint value)
{
    if (operation == 0) InterlockedAdd(output_values[key], value);
    else if (operation == 1) InterlockedMin(output_values[key], value);
    else InterlockedMax(output_values[key], value);
}

#ifdef MATHURGY_INDEXED_LOCAL
groupshared uint local_keys[256];
groupshared uint local_values[256];
#endif

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint lane : SV_GroupIndex)
{
#ifdef MATHURGY_INDEXED_LOCAL
    const uint identity = operation == 1 ? 0xffffffffu : 0u;
    local_keys[lane] = 0xffffffffu;
    local_values[lane] = identity;
    GroupMemoryBarrierWithGroupSync();

    if (id.x < count)
    {
        uint key = keys[id.x], value = values[id.x];
        uint slot = key & 255u, previous;
        InterlockedCompareExchange(local_keys[slot], 0xffffffffu, key, previous);
        if (previous == 0xffffffffu || previous == key)
        {
            if (operation == 0) InterlockedAdd(local_values[slot], value);
            else if (operation == 1) InterlockedMin(local_values[slot], value);
            else InterlockedMax(local_values[slot], value);
        }
        else publish(key, value);
    }
    GroupMemoryBarrierWithGroupSync();
    // An identity partial has no effect on caller-owned destination state.
    if (local_keys[lane] != 0xffffffffu && local_values[lane] != identity)
        publish(local_keys[lane], local_values[lane]);
#else
    if (id.x >= count) return;
    publish(keys[id.x], values[id.x]);
#endif
}

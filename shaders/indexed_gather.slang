#ifdef MATHURGY_FP32
typealias Value = float;
#else
typealias Value = uint;
#endif

[[vk::binding(0, 0)]] StructuredBuffer<Value> values : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> offsets : register(t1);
[[vk::binding(2, 0)]] StructuredBuffer<uint> incidence : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<Value> output_values : register(u0);
[[vk::push_constant]] cbuffer Dimensions
{
    uint operation, padding0, padding1, padding2;
};

Value combine(Value a, Value b)
{
#ifndef MATHURGY_FP32
    if (operation == 1) return min(a,b);
    if (operation == 2) return max(a,b);
#endif
    return a+b;
}

groupshared Value partial[128];

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint first = offsets[group.x], last = offsets[group.x+1];
    Value value = 0;
#ifndef MATHURGY_FP32
    if (operation == 1) value = 0xffffffffu;
#endif
    if (first==last)
    {
        if (lane==0) output_values[group.x]=value;
        return;
    }
    for (uint i=first+lane; i<last; i+=128)
        value = combine(value, values[incidence[i]]);
    partial[lane] = value;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride=64; stride>0; stride>>=1)
    {
        if (lane<stride) partial[lane] = combine(partial[lane],partial[lane+stride]);
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane==0) output_values[group.x] = partial[0];
}

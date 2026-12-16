#ifdef MATHURGY_FP32
typealias Value = float;
#else
typealias Value = uint;
#endif

[[vk::binding(0, 0)]] StructuredBuffer<Value> values : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> offsets : register(t1);
#ifdef MATHURGY_INDEXED_FINISH
[[vk::binding(2, 0)]] RWStructuredBuffer<Value> output_values : register(u0);
#else
[[vk::binding(2, 0)]] StructuredBuffer<uint> incidence : register(t2);
[[vk::binding(3, 0)]] RWStructuredBuffer<Value> output_values : register(u0);
#endif
[[vk::push_constant]] cbuffer Dimensions
{
    uint operation, destinations, grid_width, padding;
};

#ifdef MATHURGY_FP32
// Monotone key for all non-NaN binary32 encodings, with -0 before +0.
uint ordered_key(float x)
{
    uint bits=asuint(x);
    return bits ^ ((bits & 0x80000000u)!=0 ? 0xffffffffu : 0x80000000u);
}
#endif

Value combine(Value a, Value b)
{
#ifdef MATHURGY_FP32
    if (operation == 1) return asfloat(ordered_key(a)<=ordered_key(b)?asuint(a):asuint(b));
    if (operation == 2) return asfloat(ordered_key(a)>=ordered_key(b)?asuint(a):asuint(b));
#else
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
    uint destination=group.x+group.y*grid_width;
    if (destination>=destinations) return;
    uint first = offsets[destination], last = offsets[destination+1];
    Value value = 0;
#ifdef MATHURGY_FP32
    if (operation == 1) value = asfloat(0x7f800000u);
    if (operation == 2) value = asfloat(0xff800000u);
#else
    if (operation == 1) value = 0xffffffffu;
#endif
    if (first==last)
    {
        if (lane==0) output_values[destination]=value;
        return;
    }
    for (uint i=first+lane; i<last; i+=128)
#ifdef MATHURGY_INDEXED_FINISH
        value = combine(value, values[i]);
#else
        value = combine(value, values[incidence[i]]);
#endif
    partial[lane] = value;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride=64; stride>0; stride>>=1)
    {
        if (lane<stride) partial[lane] = combine(partial[lane],partial[lane+stride]);
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane==0) output_values[destination] = partial[0];
}

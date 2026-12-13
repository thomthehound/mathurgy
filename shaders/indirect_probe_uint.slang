[[vk::binding(0, 0)]] StructuredBuffer<uint> input_values : register(t0);
[[vk::binding(1, 0)]] StructuredBuffer<uint> element_count : register(t1);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> output_values : register(u0);
[[vk::binding(3, 0)]] cbuffer Dimensions : register(b0)
{
    uint mask, padding0, padding1, padding2;
};

// Qualification witness: record every launched lane, including partial-tile padding.
[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint value = 0xabcdef01u;
    if (id.x < element_count[0]) value = input_values[id.x] ^ mask;
    output_values[id.x] = value;
}

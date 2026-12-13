[[vk::binding(0, 0)]] StructuredBuffer<uint> element_count : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> arguments : register(u0);
[[vk::binding(2, 0)]] cbuffer Dimensions : register(b0)
{
    uint group_width, row_width, padding0, padding1;
};

[shader("compute")]
[numthreads(1, 1, 1)]
void main()
{
    uint n = element_count[0];
    uint groups = n / group_width + uint(n % group_width != 0);
    arguments[0] = min(groups, row_width);
    arguments[1] = groups == 0 ? 1 : (groups - 1) / row_width + 1;
    arguments[2] = 1;
}

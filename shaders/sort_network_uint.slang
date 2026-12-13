[[vk::binding(0, 0)]] RWStructuredBuffer<uint> keys : register(u0);
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> payloads : register(u1);
[[vk::push_constant]] cbuffer Dimensions : register(b0)
{
    uint count, padding0, padding1, padding2;
};

groupshared uint local_keys[256];
groupshared uint local_payloads[256];
groupshared uint ordinals[256];

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 lane : SV_GroupThreadID)
{
    uint t = lane.x;
    uint key = 0xffffffffu, payload = 0;
    if (t < count)
    {
        key = keys[t];
        payload = payloads[t];
    }
    local_keys[t] = key;
    local_payloads[t] = payload;
    ordinals[t] = t;
    GroupMemoryBarrierWithGroupSync();

    for (uint span = 2; span <= 256; span <<= 1)
    {
        for (uint stride = span >> 1; stride > 0; stride >>= 1)
        {
            uint other = t ^ stride;
            if (t < other)
            {
                uint a = local_keys[t], b = local_keys[other];
                uint ia = ordinals[t], ib = ordinals[other];
                bool ascending = (t & span) == 0;
                bool greater = a > b || (a == b && ia > ib);
                if (greater == ascending)
                {
                    local_keys[t] = b;
                    local_keys[other] = a;
                    ordinals[t] = ib;
                    ordinals[other] = ia;
                    uint value = local_payloads[t];
                    local_payloads[t] = local_payloads[other];
                    local_payloads[other] = value;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
    if (t < count)
    {
        keys[t] = local_keys[t];
        payloads[t] = local_payloads[t];
    }
}

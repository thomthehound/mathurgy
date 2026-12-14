// Each round transforms disjoint values, joins the entire grid and
// enqueues another round only if both the residual and budget permit it.
globallycoherent RWStructuredBuffer<uint> data : register(u0);

struct Input
{
    uint count;
    uint budget;
};

struct [NodeTrackRWInputSharing] RoundRecord
{
    uint3 grid : SV_DispatchGrid;
    uint count;
    uint budget;
    uint completed;
    uint shift;
    uint partials[256];
};

groupshared uint partial[128];
groupshared uint total;

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeIsProgramEntry]
[NodeDispatchGrid(1,1,1)]
[NumThreads(1,1,1)]
void Start(DispatchNodeInputRecord<Input> input,
           [NodeID("Round")] [MaxRecords(1)] NodeOutput<RoundRecord> next)
{
    uint n = input.Get().count;
    uint budget = input.Get().budget;
    GroupNodeOutputRecords<RoundRecord> output = next.GetGroupNodeOutputRecords(budget != 0 ? 1 : 0);
    if (budget != 0)
    {
        output.Get().grid = uint3((n+127)/128,1,1);
        output.Get().count = n;
        output.Get().budget = budget;
        output.Get().completed = 0;
        output.Get().shift = 1;
    }
    else
    {
        data[n] = 0;
        data[n+1] = 0;
    }
    output.OutputComplete();
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(256,1,1)]
[NodeMaxRecursionDepth(8)]
[NumThreads(128,1,1)]
void Round(globallycoherent RWDispatchNodeInputRecord<RoundRecord> input,
           uint3 group : SV_GroupID, uint lane : SV_GroupIndex,
           [NodeID("Round")] [MaxRecords(1)] NodeOutput<RoundRecord> next)
{
    uint n = input.Get().count;
    uint completed = input.Get().completed + 1;
    uint row = group.x*128+lane;
    uint v = 0;
    if (row < n)
    {
        v = data[row] >> input.Get().shift;
        data[row] = v;
    }
    partial[lane] = v;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride=64; stride!=0; stride>>=1)
    {
        if (lane < stride) partial[lane] += partial[lane+stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0) input.Get().partials[group.x] = partial[0];
    // Publish both the disjoint vector writes and the reduction partial.
    Barrier(UAV_MEMORY | NODE_INPUT_MEMORY, DEVICE_SCOPE | GROUP_SYNC);
    if (input.FinishedCrossGroupSharing())
    {
        if (lane == 0)
        {
            uint sum = 0;
            for (uint i=0; i<input.Get().grid.x; ++i) sum += input.Get().partials[i];
            total = sum;
            data[n+2+completed-1] = sum;
        }
        GroupMemoryBarrierWithGroupSync();
        bool more = total != 0 && completed < input.Get().budget;
        GroupNodeOutputRecords<RoundRecord> output = next.GetGroupNodeOutputRecords(more ? 1 : 0);
        if (more)
        {
            if (lane == 0)
            {
                output.Get().grid = input.Get().grid;
                output.Get().count = n;
                output.Get().budget = input.Get().budget;
                output.Get().completed = completed;
                output.Get().shift = 1 + (total & 1u);
            }
        }
        else if (lane == 0)
        {
            data[n] = completed;
            data[n+1] = total;
        }
        output.OutputComplete();
    }
}

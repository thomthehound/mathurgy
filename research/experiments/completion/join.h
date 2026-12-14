// Every producer publishes one disjoint partial before its arrival.
#ifdef MATHURGY_GLSL
shared uint last_group;

bool publish_partial(uint group, uint lane, Partial sum)
{
    if (lane==0)
    {
        store_partial(group,sum);
        uint previous=atomicAdd(arrivals[0],1u,gl_ScopeDevice,gl_StorageSemanticsBuffer,
            gl_SemanticsAcquireRelease);
        last_group=uint(previous+1u==tiles);
    }
    controlBarrier(gl_ScopeWorkgroup,gl_ScopeDevice,
        gl_StorageSemanticsShared|gl_StorageSemanticsBuffer,gl_SemanticsAcquireRelease);
    return last_group!=0;
}
void reset_arrivals()
{
    atomicStore(arrivals[0],0u,gl_ScopeDevice,gl_StorageSemanticsBuffer,gl_SemanticsRelease);
}
#else
groupshared uint last_group;

bool publish_partial(uint group, uint lane, Partial sum)
{
    if (lane == 0)
    {
        store_partial(group,sum);
        DeviceMemoryBarrier();
        uint previous;
        InterlockedAdd(arrivals[0],1u,previous);
        last_group=uint(previous+1==tiles);
    }
    GroupMemoryBarrierWithGroupSync();
    if (last_group==0) return false;
    DeviceMemoryBarrier();
    return true;
}
void reset_arrivals()
{
    uint previous;
    InterlockedExchange(arrivals[0],0u,previous);
}
#endif

bool gather_partial(uint group,uint lane,inout Partial sum)
{
    if (tiles==1) return true;
    if (!publish_partial(group,lane,sum)) return false;
#ifdef MATHURGY_GLSL
    sum = Partial(0);
#else
    sum = (Partial)0;
#endif
    for (uint i=lane; i<tiles; i+=128) sum += load_partial(i);
    sum = row_reduce(sum,lane,populated_row_width(tiles));
    return true;
}

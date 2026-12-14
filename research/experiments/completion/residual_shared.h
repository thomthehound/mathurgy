#include "cg_recurrence.slangh"
#ifdef MATHURGY_PRECONDITIONED
#ifdef MATHURGY_GLSL
#define Partial vec2
#else
#define Partial float2
#endif
#else
#define Partial float
#endif
#define ReductionValue Partial
#include "row_reduce.slangh"
#ifdef MATHURGY_GLSL
#define float2 vec2
#endif
#include "cg_update_tile.slangh"

void store_partial(uint group,Partial sum)
{
#ifdef MATHURGY_PRECONDITIONED
    residual_partials[group]=sum.x;
    residual_partials[tiles+group]=sum.y;
#else
    residual_partials[group]=sum;
#endif
}
Partial load_partial(uint group)
{
#ifdef MATHURGY_PRECONDITIONED
    return Partial(residual_partials[group],residual_partials[tiles+group]);
#else
    return residual_partials[group];
#endif
}
#include "join.h"

groupshared uint prior_status;
groupshared float alpha_value;

void residual_step(uint group,uint lane)
{
    // Only the leaders read the prior state. Their arrival operations
    // order those reads before the last leader publishes the new state.
    if (lane==0)
    {
        prior_status=state[0];
        alpha_value=asfloat(state[3]);
    }
    GroupMemoryBarrierWithGroupSync();
    if (prior_status!=0)
    {
        // Curvature breakdown: no solution or residual writes are allowed.
        // The direction dispatch retires the row packet.
        if (group==0 && lane==0) update_args[0]=1;
        return;
    }
    Partial sum=update_tile(group,lane,alpha_value);
    sum=row_reduce(sum,lane,128);
    if (!gather_partial(group,lane,sum)) return;
    if (lane==0)
    {
#ifdef MATHURGY_PRECONDITIONED
        advance(sum.x,sum.y,2u,tolerance_squared);
#else
        advance(sum,0.0f,2u,tolerance_squared);
#endif
        if (state[0]!=0) update_args[0]=1;
        if (tiles!=1) reset_arrivals();
    }
}

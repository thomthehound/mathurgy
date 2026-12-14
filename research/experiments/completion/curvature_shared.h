#include "cg_recurrence.slangh"
#define ReductionValue float
#include "row_reduce.slangh"
#undef ReductionValue
#include "csr_row_dot.slangh"

// The same scalar CSR producer and two-level reduction tree as the
// multipass recurrence. Only the elected group advances the scalar state.
void curvature(uint group, uint lane)
{
    float sum = 0.0f;
    uint first = group*256;
    for (uint row=first+lane; row<min(first+256u,rows); row+=128)
    {
        float value = row_dot(row,0,1);
        product[row] = value;
        sum += vector_values[row]*value;
    }
    sum = row_reduce(sum,lane,128);
    if (tiles != 1)
    {
        if (!publish_partial(group,lane,sum)) return;
        sum = 0.0f;
        for (uint i=lane; i<tiles; i+=128) sum += dot_partials[i];
        sum = row_reduce(sum,lane,128);
    }
    if (lane == 0)
    {
        advance(sum,0.0f,1u,0.0f);
        if (state[0]!=0) update_args[0]=0;
        if (tiles != 1) reset_arrivals();
    }
}

using namespace linalg;

[[vk::binding(0, 0)]] StructuredBuffer<int8_t> a_low;
[[vk::binding(1, 0)]] StructuredBuffer<int8_t> a_high;
[[vk::binding(2, 0)]] StructuredBuffer<int8_t> b_low;
[[vk::binding(3, 0)]] StructuredBuffer<int8_t> b_high;
[[vk::binding(4, 0)]] RWStructuredBuffer<int> c;
[[vk::push_constant]] cbuffer Dimensions
{
    uint rows, cols, inner, padding;
};

typealias TileA = CoopMat<int8_t, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias TileB = CoopMat<int8_t, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias TileC = CoopMat<int, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;

void store_result(TileC low, TileC cross, TileC high, uint offset)
{
    // Matching accumulator fragments have identical element distributions.
    // Reconstruct exact two's-complement words before storing either plane.
    for (uint i = 0; i < TileC.GetLength(); ++i)
    {
        int p0 = low[i], p1 = cross[i], p2 = high[i];
        uint u0 = asuint(p0), u1 = asuint(p1) << 8, u2 = asuint(p2) << 16;
        uint s = u0 + u1, t = s + u2;
        uint h = asuint(p0 >> 31) + asuint(p1 >> 24) + asuint(p2 >> 16)
                 + uint(s < u0) + uint(t < s);
        low[i] = asint(t);
        high[i] = asint(h);
    }
    low.Store<CoopMatMatrixLayout.RowMajor>(c, offset, cols);
    high.Store<CoopMatMatrixLayout.RowMajor>(c, rows * cols + offset, cols);
}

// Each subgroup owns one or two output tiles; the middle coefficient
// combines both cross products without overflow.
[shader("compute")]
#ifdef MATHURGY_MATRIX_BLOCKED
[numthreads(64, 1, 1)]
#else
[numthreads(32, 1, 1)]
#endif
void main(uint3 group : SV_GroupID)
{
#ifdef MATHURGY_MATRIX_BLOCKED
    uint row = group.y * 32, col = group.x * 32 + 16 * WaveGetWaveIndex();
    TileC low1 = TileC(0), cross1 = TileC(0), high1 = TileC(0);
#else
    uint row = group.y * 16, col = group.x * 16;
#endif
    TileC low = TileC(0), cross = TileC(0), high = TileC(0);
    for (uint k = 0; k < inner; k += 16)
    {
        let al = TileA.Load<CoopMatMatrixLayout.RowMajor>(a_low, row * inner + k, inner);
        let ah = TileA.Load<CoopMatMatrixLayout.RowMajor>(a_high, row * inner + k, inner);
        let bl = TileB.Load<CoopMatMatrixLayout.RowMajor>(b_low, k * cols + col, cols);
        let bh = TileB.Load<CoopMatMatrixLayout.RowMajor>(b_high, k * cols + col, cols);
        low = coopMatMulAdd<int, false>(al, bl, low);
        cross = coopMatMulAdd<int, false>(al, bh, cross);
        cross = coopMatMulAdd<int, false>(ah, bl, cross);
        high = coopMatMulAdd<int, false>(ah, bh, high);
#ifdef MATHURGY_MATRIX_BLOCKED
        let al1 = TileA.Load<CoopMatMatrixLayout.RowMajor>(a_low, (row + 16) * inner + k, inner);
        let ah1 = TileA.Load<CoopMatMatrixLayout.RowMajor>(a_high, (row + 16) * inner + k, inner);
        low1 = coopMatMulAdd<int, false>(al1, bl, low1);
        cross1 = coopMatMulAdd<int, false>(al1, bh, cross1);
        cross1 = coopMatMulAdd<int, false>(ah1, bl, cross1);
        high1 = coopMatMulAdd<int, false>(ah1, bh, high1);
#endif
    }
    store_result(low, cross, high, row * cols + col);
#ifdef MATHURGY_MATRIX_BLOCKED
    store_result(low1, cross1, high1, (row + 16) * cols + col);
#endif
}

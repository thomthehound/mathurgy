using namespace linalg;

#ifdef MATHURGY_MATRIX_INT8
typealias Operand = int8_t;
typealias Accumulator = int;
#else
typealias Operand = half;
typealias Accumulator = float;
#endif

[[vk::binding(0, 0)]] StructuredBuffer<Operand> a;
[[vk::binding(1, 0)]] StructuredBuffer<Operand> b;
[[vk::binding(2, 0)]] RWStructuredBuffer<Accumulator> c;
[[vk::push_constant]] cbuffer Dimensions
{
    uint rows;
    uint cols;
    uint inner;
    uint padding;
};

typealias TileA = CoopMat<Operand, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias TileB = CoopMat<Operand, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias TileC = CoopMat<Accumulator, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;

#ifdef MATHURGY_MATRIX_BLOCKED
// Four subgroups compute a 64x64 workgroup tile. Each subgroup retains four
// accumulators and reuses two A and two B fragments for four matrix MACs.
// M and N are multiples of 32, K a multiple of 16.
[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID)
{
    uint wave = WaveGetWaveIndex();
    uint row = group.y * 64 + (wave / 2) * 32;
    uint col = group.x * 64 + (wave % 2) * 32;
    if (row >= rows || col >= cols) return;
    TileC c00 = TileC(Accumulator(0));
    TileC c01 = TileC(Accumulator(0));
    TileC c10 = TileC(Accumulator(0));
    TileC c11 = TileC(Accumulator(0));
    for (uint k = 0; k < inner; k += 16)
    {
        let a0 = TileA.Load<CoopMatMatrixLayout.RowMajor>(a, row * inner + k, inner);
        let a1 = TileA.Load<CoopMatMatrixLayout.RowMajor>(a, (row + 16) * inner + k, inner);
        let b0 = TileB.Load<CoopMatMatrixLayout.RowMajor>(b, k * cols + col, cols);
        let b1 = TileB.Load<CoopMatMatrixLayout.RowMajor>(b, k * cols + col + 16, cols);
        c00 = coopMatMulAdd<Accumulator, false>(a0, b0, c00);
        c01 = coopMatMulAdd<Accumulator, false>(a0, b1, c01);
        c10 = coopMatMulAdd<Accumulator, false>(a1, b0, c10);
        c11 = coopMatMulAdd<Accumulator, false>(a1, b1, c11);
    }
    c00.Store<CoopMatMatrixLayout.RowMajor>(c, row * cols + col, cols);
    c01.Store<CoopMatMatrixLayout.RowMajor>(c, row * cols + col + 16, cols);
    c10.Store<CoopMatMatrixLayout.RowMajor>(c, (row + 16) * cols + col, cols);
    c11.Store<CoopMatMatrixLayout.RowMajor>(c, (row + 16) * cols + col + 16, cols);
}
#else
// One full 32-lane subgroup owns one output tile. All dimensions are multiples of 16.
[shader("compute")]
[numthreads(32, 1, 1)]
void main(uint3 group : SV_GroupID)
{
    uint row = group.y * 16;
    uint col = group.x * 16;
    TileC accumulator = TileC(Accumulator(0));
    for (uint k = 0; k < inner; k += 16)
    {
        let lhs = TileA.Load<CoopMatMatrixLayout.RowMajor>(a, row * inner + k, inner);
        let rhs = TileB.Load<CoopMatMatrixLayout.RowMajor>(b, k * cols + col, cols);
        accumulator = coopMatMulAdd<Accumulator, false>(lhs, rhs, accumulator);
    }
    accumulator.Store<CoopMatMatrixLayout.RowMajor>(c, row * cols + col, cols);
}
#endif

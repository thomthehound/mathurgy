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
[[vk::binding(3, 0)]] cbuffer Dimensions
{
    uint rows;
    uint cols;
    uint inner;
    uint padding;
};

typealias TileA = CoopMat<Operand, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias TileB = CoopMat<Operand, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias TileC = CoopMat<Accumulator, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;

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

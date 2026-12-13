using namespace linalg;

[[vk::binding(0, 0)]] StructuredBuffer<half> a;
[[vk::binding(1, 0)]] StructuredBuffer<half> b;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> c;
[[vk::binding(3, 0)]] cbuffer Dimensions
{
    uint rows;
    uint cols;
    uint inner;
    uint padding;
};

typealias TileA = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias TileB = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias TileC = CoopMat<float, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;

// One full 32-lane subgroup owns one output tile. All dimensions are multiples of 16.
[shader("compute")]
[numthreads(32, 1, 1)]
void main(uint3 group : SV_GroupID)
{
    uint row = group.y * 16;
    uint col = group.x * 16;
    TileC accumulator = TileC(0.0f);
    for (uint k = 0; k < inner; k += 16)
    {
        let lhs = TileA.Load<CoopMatMatrixLayout.RowMajor>(a, row * inner + k, inner);
        let rhs = TileB.Load<CoopMatMatrixLayout.RowMajor>(b, k * cols + col, cols);
        accumulator = coopMatMulAdd<float, false>(lhs, rhs, accumulator);
    }
    accumulator.Store<CoopMatMatrixLayout.RowMajor>(c, row * cols + col, cols);
}

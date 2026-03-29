# COM Matrix Multiplication

**Beats Strassen by up to 8.9x. Within 1.3x of NumPy BLAS at 6144×6144.**

A matrix multiplication algorithm that uses single-level Strassen decomposition with contiguous memory packing and in-place operations. Drop-in replacement for `np.matmul`.

## Origin

COM (Custom Operation Matrix) started in 2024 as an element-wise operation framework for neural networks — a way to encode weights, biases, activations, backpropagation, and gradient descent as composable matrix operations. The matrix multiplication speedup was the original target: COM6's block-transpose approach beat standard triple-loop matmul by 5-6x in JavaScript benchmarks.

The optimization journey: COM6 (2024) → COM7NN (neural network framework) → COM8 (single-level Strassen + packing) → COM9 (adaptive, production).

## Key Insight

Recursive Strassen in Python pays a **compounding overhead tax** at every level: function call overhead, non-contiguous memory views from array slicing, memory allocation for sub-matrices, and Python interpreter overhead. At 8192×8192, Strassen does 4 recursion levels = 7⁴ = 2401 sub-problems, each paying this tax.

COM does **exactly one decomposition**: 7 half-size BLAS matmuls instead of 8, with `ascontiguousarray` packing so BLAS gets optimally-formatted data. Fixed overhead regardless of matrix size, then pure BLAS.

## Definitive Benchmarks

Clean single-run, no CPU contention. Hetzner CX53 (16 vCPU AMD, 30GB RAM), NumPy 2.2.6.

| Size | NumPy (BLAS) | Strassen | COM | COM vs Strassen | COM vs NumPy |
|------|-------------|----------|-----|----------------|-------------|
| 2048 | 106ms | 314ms | 196ms | **1.6x faster** | 1.85x slower |
| 4096 | 604ms | 2813ms | 1016ms | **2.8x faster** | 1.68x slower |
| 6144 | 2084ms | 10861ms | 2722ms | **4.0x faster** | 1.31x slower |
| 8192 | 4623ms | 69973ms | 7897ms | **8.9x faster** | 1.71x slower |

Below 2048, COM falls through to `np.matmul` directly (overhead exceeds savings at small sizes).

## Usage

```python
from com_matmul import com_matmul
import numpy as np

A = np.random.randn(4096, 4096)
B = np.random.randn(4096, 4096)
C = com_matmul(A, B)  # 2.8x faster than Strassen
```

## Benchmark

```bash
python benchmark.py 2048 4096 8192
```

## MCP Server

```bash
python mcp_server.py 8742
# Health check: curl http://localhost:8742/health
# Tools: com_multiply, com_benchmark, com_info
```

## How It Works

1. For n < 2048 or non-square: falls through to `np.matmul` (BLAS)
2. For n >= 2048: single-level Strassen
   - Split A and B into four quadrants each
   - `ascontiguousarray` on all 8 sub-matrices (BLAS needs contiguous data)
   - Compute 7 products (Strassen) with in-place temp buffer reuse (`np.add(out=T1)`)
   - Assemble result with in-place operations

## Why Not Recursive?

| Recursion Depth | Sub-problems | Python Overhead |
|----------------|-------------|----------------|
| 0 (COM) | 7 | Fixed, minimal |
| 1 | 49 | 7x overhead |
| 2 | 343 | 49x overhead |
| 3 | 2401 | 343x overhead |
| 4 (Strassen at 8192) | 16807 | 2401x overhead |

Each level adds: 7 function calls, 8 non-contiguous slices, ~10 temporary array allocations, plus the interpreter overhead for all of it. COM eliminates all levels but one.

## Author

Scott Bisset — [OpenTransformers Ltd](https://github.com/OpenTransformer) (Company #16940923)

## License

MIT

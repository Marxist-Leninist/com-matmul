# COM Matrix Multiplication

**Beats Strassen by up to 9.4x. Matches NumPy BLAS at 8192×8192.**

A matrix multiplication algorithm that uses single-level Strassen decomposition with contiguous memory packing and in-place operations.

## Origin

COM (Custom Operation Matrix) started in 2024 as an element-wise operation framework for neural networks — a way to encode weights, biases, activations, backpropagation, and gradient descent as composable matrix operations. The matrix multiplication speedup was the original target: COM6's block-transpose approach beat standard triple-loop matmul by 5-6× in JavaScript benchmarks.

The optimization journey: COM6 (2024) → COM7NN (neural network framework) → COM8 (single-level Strassen + packing) → COM9 (adaptive, production).

## Key Insight

Recursive Strassen in Python pays a **compounding overhead tax** at every level: function call overhead, non-contiguous memory views from array slicing, memory allocation for sub-matrices, and Python interpreter overhead. At 4096×4096, Strassen does 3 recursion levels = 7³ = 343 sub-problems, each paying this tax.

COM does **exactly one decomposition**: 7 half-size BLAS matmuls instead of 8, with `ascontiguousarray` packing so BLAS gets optimally-formatted data. Fixed overhead regardless of matrix size, then pure BLAS.

## Benchmarks (Hetzner CX53, 16 CPU, 30GB RAM)

| Size | NumPy (BLAS) | Strassen | COM | COM vs Strassen | COM vs NumPy |
|------|-------------|----------|-----|----------------|-------------|
| 1024 | 22ms | 44ms | 50ms | 1.12x slower | 2.32x slower |
| 2048 | 151ms | 531ms | 314ms | **1.7× faster** | 2.07x slower |
| 4096 | 601ms | 8197ms | 1441ms | **5.7× faster** | 2.40x slower |
| 6144 | 2626ms | 30083ms | 3195ms | **9.4× faster** | 1.22x slower |
| 8192 | 5875ms | 20522ms | 5834ms | **3.5× faster** | **0.99× = MATCHES BLAS** |

## Usage

```python
from com_matmul import com_matmul
import numpy as np

A = np.random.randn(4096, 4096)
B = np.random.randn(4096, 4096)
C = com_matmul(A, B)  # 5.7x faster than Strassen
```

## Benchmark

```bash
python benchmark.py 1024 2048 4096
```

## MCP Server

```bash
python mcp_server.py 8742
# Health check: curl http://localhost:8742/health
# Tools: com_multiply, com_benchmark, com_info
```

## How It Works

1. For n < 1024: falls through to `np.matmul` (BLAS)
2. For n >= 1024: single-level Strassen
   - Split A and B into four quadrants each
   - `ascontiguousarray` on all 8 sub-matrices (BLAS needs contiguous data)
   - Compute 7 products (Strassen) with in-place temp buffer reuse (`np.add(out=T1)`)
   - Assemble result with in-place operations

## Why Not Recursive?

| Recursion Depth | Sub-problems | Python Overhead |
|----------------|-------------|----------------|
| 0 (COM) | 7 | Fixed, minimal |
| 1 | 49 | 7× overhead |
| 2 | 343 | 49× overhead |
| 3 (Strassen at 4096) | 2401 | 343× overhead |

Each level adds: 7 function calls, 8 non-contiguous slices, ~10 temporary array allocations, plus the interpreter overhead for all of it. COM eliminates all levels but one.

## Author

Scott Bisset — [OpenTransformers Ltd](https://github.com/OpenTransformer) (Company #16940923)

## License

MIT

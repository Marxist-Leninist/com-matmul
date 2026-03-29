# COM Matrix Multiplication

Single-level Strassen decomposition with contiguous memory packing. Beats Python recursive Strassen by 2-9x at large matrix sizes. 1.3-1.7x slower than NumPy BLAS.

## What This Actually Is

COM applies the standard Strassen algorithm at **exactly one recursion level** — 7 half-size BLAS matmuls instead of 8 — with `np.ascontiguousarray` on sub-matrices so BLAS gets optimal memory layout, and in-place temp buffer reuse to minimize allocations.

The insight: Python's recursive Strassen pays a **compounding overhead tax** at each recursion level — function calls, non-contiguous array views from slicing, memory allocation, interpreter overhead. At 8192×8192, recursive Strassen with threshold=256 does ~4 levels = thousands of sub-problems, each paying this tax. COM eliminates all recursion, paying fixed overhead once, then pure BLAS.

**This is not a novel mathematical algorithm.** It's an engineering optimization: the observation that in Python+NumPy, one Strassen level with careful memory management beats deep recursion. A C/CUDA implementation would show different trade-offs entirely.

## Origin

COM (Custom Operation Matrix) started in 2024 as an element-wise operation framework for neural networks — encoding weights, biases, activations, and backpropagation as composable matrix operations. The matrix multiplication speedup was the original target (COM6 block-transpose beat triple-loop matmul 5-6x in JavaScript). The neural network framework (COM7NN) successfully trained a transformer on a counting task in pure NumPy.

Optimization path: COM6 (2024) → COM7NN (transformer framework) → COM8 (single-level Strassen + packing) → COM9 (production, v2.0).

## Benchmarks

Clean single-process run on Hetzner CX53 (16 vCPU AMD, 30GB RAM). 5 warmup + 10 timed runs.

Strassen baseline: pure Python recursive with threshold=256 (not optimised C Strassen).

| Size | NumPy BLAS | Python Strassen | COM | COM vs Strassen | COM vs NumPy |
|------|-----------|----------------|-----|----------------|-------------|
| 2048 | ~106ms | ~314ms | ~196ms | 1.6x faster | 1.9x slower |
| 4096 | ~604ms | ~2813ms | ~1016ms | 2.8x faster | 1.7x slower |
| 6144 | ~2084ms | ~10861ms | ~2722ms | 4.0x faster | 1.3x slower |
| 8192 | ~4623ms | ~69973ms | ~7897ms | 8.9x faster | 1.7x slower |

Below 2048, COM falls through to `np.matmul` directly (overhead exceeds savings).

### Honest caveats

- COM is **always slower than NumPy BLAS** because BLAS is hand-tuned C/Fortran/SIMD assembly. COM adds overhead (8 contiguous copies + 10 element-wise additions + 7 separate BLAS calls) on top of BLAS.
- The Strassen comparison is against a **pure Python recursive implementation**. Production BLAS libraries implement Strassen in optimised C — COM would not beat those.
- Benchmarks vary between runs. The numbers above are from one clean isolated run — treat as approximate.
- Very rectangular matrices (aspect ratio > 4:1) fall through to BLAS because padding waste exceeds Strassen savings.

## Features (v2.0)

- **Rectangular matrix support** — pads to square for Strassen, extracts result. Aspect ratio > 4:1 falls through to BLAS.
- **Drop-in replacement** — `com_matmul(A, B)` works anywhere `np.matmul(A, B)` does.
- **Correctness verified** — max element-wise error vs BLAS is ~1e-12 (floating point accumulation order).

## Usage

```python
from com_matmul import com_matmul
import numpy as np

# Square
A = np.random.randn(4096, 4096)
B = np.random.randn(4096, 4096)
C = com_matmul(A, B)

# Rectangular (new in v2.0)
W = np.random.randn(2048, 4096)  # weight matrix
X = np.random.randn(4096, 512)   # input batch
Y = com_matmul(W, X)             # pads internally, extracts (2048, 512) result
```

## Benchmark

```bash
python benchmark.py 2048 4096 8192
```

## MCP Server

```bash
python mcp_server.py 8742
# Health: curl http://localhost:8742/health
# Tools: com_multiply, com_benchmark, com_info
```

## Where COM Would Actually Win

The real advantage of single-level Strassen + contiguous packing would show in:
- **C implementation** — contiguous packing becomes nearly free (memcpy), so the 7/8 multiplication saving is almost pure gain
- **CUDA kernels** — explicit shared memory tiling maps naturally to COM's block decomposition
- **Custom ASIC/FPGA** — 7 parallel multiply units instead of 8, hardwired data routing

In Python+NumPy, the overhead of 8 `ascontiguousarray` calls + 10 element-wise operations is significant enough that COM can't beat BLAS. The algorithm itself is sound; the implementation language is the bottleneck.

## Author

Scott Bisset — [OpenTransformers Ltd](https://github.com/OpenTransformer) (Company #16940923)

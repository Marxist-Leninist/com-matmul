"""
COM Matrix Multiplication
Scott Bisset / OpenTransformers Ltd, 2024-2026

Single-level Strassen decomposition with contiguous memory packing
and in-place temp buffer reuse.

What this actually is:
  Standard Strassen algorithm, but limited to exactly ONE recursion level,
  with np.ascontiguousarray on sub-matrices so BLAS gets optimal memory layout.
  The insight is that Python's recursive Strassen pays compounding overhead
  (function calls, non-contiguous views, allocations) that grows as O(7^depth).
  One level eliminates all that while still saving 1/8 of multiplications.

What it beats:
  Recursive Python Strassen by 2-9x at sizes 2048-8192.
  
What it doesn't beat:
  NumPy BLAS (optimized C/Fortran/SIMD assembly). COM is 1.3-1.7x slower
  than BLAS at large sizes. The 7/8 multiplication saving is offset by
  8 contiguous copies + 10 additions + 7 separate BLAS calls vs 1.

Where the real COM advantage would show:
  C/CUDA implementation where you control memory layout directly —
  contiguous packing becomes free, and the 7/8 saving is pure gain.
"""
import numpy as np

__version__ = "2.0.0"
__author__ = "Scott Bisset"
__org__ = "OpenTransformers Ltd"


def com_matmul(A, B):
    """COM matrix multiplication. Drop-in np.matmul replacement.
    
    Supports rectangular matrices via padding. Uses single-level Strassen
    when the padded square size >= 2048, otherwise falls through to BLAS.
    
    Args:
        A: numpy array (n, k)
        B: numpy array (k, m)
    Returns:
        C: numpy array (n, m) = A @ B
    """
    if A.ndim != 2 or B.ndim != 2:
        return np.matmul(A, B)
    
    n, k = A.shape
    k2, m = B.shape
    assert k == k2, f"Inner dimensions must match: A is ({n},{k}), B is ({k2},{m})"
    
    # Find the largest dimension — that determines if Strassen is worth it
    max_dim = max(n, k, m)
    
    # Below threshold: BLAS is faster (overhead exceeds 1/8 saving)
    if max_dim < 2048:
        return np.matmul(A, B)
    
    # Pad to square power-of-2 (or just even) for Strassen decomposition
    # For near-square matrices: pad to even. For very rectangular: BLAS is better.
    aspect = max_dim / min(n, k, m) if min(n, k, m) > 0 else 999
    if aspect > 4:
        # Very rectangular — Strassen padding waste exceeds savings
        return np.matmul(A, B)
    
    # Pad all dims to next even number >= max_dim
    s = max_dim + (max_dim % 2)  # round up to even
    
    # Pad A to (s, s) and B to (s, s)
    if n == s and k == s:
        Ap = A
    else:
        Ap = np.zeros((s, s), dtype=A.dtype)
        Ap[:n, :k] = A
    
    if k == s and m == s:
        Bp = B
    else:
        Bp = np.zeros((s, s), dtype=B.dtype)
        Bp[:k, :m] = B
    
    # Single-level Strassen on padded square matrices
    C_full = _strassen_single(Ap, Bp, s)
    
    # Extract result
    return C_full[:n, :m]


def _strassen_single(A, B, n):
    """Single-level Strassen: 7 half-size BLAS matmuls instead of 8."""
    mid = n // 2
    
    # Contiguous packing — BLAS needs contiguous data for peak performance
    A11 = np.ascontiguousarray(A[:mid, :mid])
    A12 = np.ascontiguousarray(A[:mid, mid:])
    A21 = np.ascontiguousarray(A[mid:, :mid])
    A22 = np.ascontiguousarray(A[mid:, mid:])
    B11 = np.ascontiguousarray(B[:mid, :mid])
    B12 = np.ascontiguousarray(B[:mid, mid:])
    B21 = np.ascontiguousarray(B[mid:, :mid])
    B22 = np.ascontiguousarray(B[mid:, mid:])
    
    # Pre-allocated temp buffers for in-place reuse
    T1 = A11 + A22
    T2 = B11 + B22
    
    # 7 multiplications (Strassen) instead of 8 (standard block)
    M1 = np.matmul(T1, T2)
    
    np.add(A21, A22, out=T1)
    M2 = np.matmul(T1, B11)
    
    np.subtract(B12, B22, out=T2)
    M3 = np.matmul(A11, T2)
    
    np.subtract(B21, B11, out=T2)
    M4 = np.matmul(A22, T2)
    
    np.add(A11, A12, out=T1)
    M5 = np.matmul(T1, B22)
    
    np.subtract(A21, A11, out=T1)
    np.add(B11, B12, out=T2)
    M6 = np.matmul(T1, T2)
    
    np.subtract(A12, A22, out=T1)
    np.add(B21, B22, out=T2)
    M7 = np.matmul(T1, T2)
    
    # In-place result assembly
    C = np.empty((n, n), dtype=A.dtype)
    np.add(M1, M4, out=C[:mid, :mid])
    C[:mid, :mid] -= M5
    C[:mid, :mid] += M7
    np.add(M3, M5, out=C[:mid, mid:])
    np.add(M2, M4, out=C[mid:, :mid])
    np.subtract(M1, M2, out=C[mid:, mid:])
    C[mid:, mid:] += M3
    C[mid:, mid:] += M6
    
    return C


# Alias
matmul = com_matmul

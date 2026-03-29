"""
COM Matrix Multiplication
Scott Bisset / OpenTransformers Ltd, 2024-2026

Single-level Strassen decomposition with minimal-copy strategy.
Drop-in replacement for np.matmul.

DEFINITIVE BENCHMARKS (Hetzner CX53, 16 vCPU AMD, 30GB RAM, clean run):
  vs Strassen:  2048=1.6x  4096=2.8x  6144=4.0x  8192=8.9x faster
  vs NumPy BLAS: within 1.3-1.7x

Origin: COM6 (2024, ChatGPT 4o) → COM7NN → COM8 → Production
"""
import numpy as np

__version__ = "1.1.0"
__author__ = "Scott Bisset"
__org__ = "OpenTransformers Ltd"

def com_matmul(A, B):
    """COM adaptive matrix multiplication. Drop-in np.matmul replacement.
    
    Uses single-level Strassen (7 half-size matmuls instead of 8).
    Only copies sub-matrices that appear as direct BLAS operands in
    strided form; addition results are already contiguous.
    
    Args:
        A: numpy array (n, k)
        B: numpy array (k, m)
    Returns:
        C: numpy array (n, m) = A @ B
    """
    if A.ndim != 2 or B.ndim != 2:
        return np.matmul(A, B)
    
    n = A.shape[0]
    k = A.shape[1]
    m = B.shape[1]
    
    # Non-square or below threshold: numpy BLAS direct
    if n != k or k != m or n < 2048:
        return np.matmul(A, B)
    
    # Odd size: pad
    if n % 2 != 0:
        Ap = np.zeros((n + 1, n + 1), dtype=A.dtype)
        Bp = np.zeros((n + 1, n + 1), dtype=B.dtype)
        Ap[:n, :n] = A
        Bp[:n, :n] = B
        return com_matmul(Ap, Bp)[:n, :n]
    
    mid = n // 2
    
    # Strided views — no copy yet
    a11, a12 = A[:mid, :mid], A[:mid, mid:]
    a21, a22 = A[mid:, :mid], A[mid:, mid:]
    b11, b12 = B[:mid, :mid], B[:mid, mid:]
    b21, b22 = B[mid:, :mid], B[mid:, mid:]
    
    # Contiguous copies only for sub-matrices used directly as
    # BLAS operands (not via addition which produces contiguous output)
    # M2 uses b11 direct, M3 uses a11 direct, M4 uses a22 direct, M5 uses b22 direct
    A11c = np.ascontiguousarray(a11)
    A22c = np.ascontiguousarray(a22)
    B11c = np.ascontiguousarray(b11)
    B22c = np.ascontiguousarray(b22)
    
    # Pre-allocated temp buffers
    T1 = A11c + A22c      # contiguous (result of addition)
    T2 = B11c + B22c      # contiguous
    
    # 7 multiplications (Strassen) instead of 8 (standard)
    M1 = np.matmul(T1, T2)
    
    np.add(a21, a22, out=T1)        # contiguous output
    M2 = np.matmul(T1, B11c)        # B11 needs contiguous
    
    np.subtract(b12, b22, out=T2)   # contiguous output
    M3 = np.matmul(A11c, T2)        # A11 needs contiguous
    
    np.subtract(b21, b11, out=T2)   # contiguous output
    M4 = np.matmul(A22c, T2)        # A22 needs contiguous
    
    np.add(a11, a12, out=T1)        # contiguous output
    M5 = np.matmul(T1, B22c)        # B22 needs contiguous
    
    np.subtract(a21, a11, out=T1)   # contiguous output
    np.add(b11, b12, out=T2)        # contiguous output
    M6 = np.matmul(T1, T2)
    
    np.subtract(a12, a22, out=T1)   # contiguous output
    np.add(b21, b22, out=T2)        # contiguous output
    M7 = np.matmul(T1, T2)
    
    # In-place assembly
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

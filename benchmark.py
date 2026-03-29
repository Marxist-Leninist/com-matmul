"""
COM Matrix Multiplication Benchmark
Proper methodology: 5 warmup runs, 10 timed runs, reports mean/std/min.
Compares COM vs NumPy BLAS vs optimized recursive Strassen.
"""
import numpy as np
import time
import sys
from com_matmul import com_matmul


def strassen_recursive(A, B, threshold=256):
    """Recursive Strassen with optimized threshold.
    
    Note: This is a pure Python implementation. Production Strassen
    implementations (e.g., in BLAS libraries) are much faster because
    they avoid Python overhead entirely. COM's advantage over this
    implementation is primarily about avoiding Python recursion overhead,
    not about algorithmic superiority over Strassen itself.
    """
    n = A.shape[0]
    if n <= threshold:
        return np.matmul(A, B)
    if n % 2 != 0:
        A = np.pad(A, ((0, 1), (0, 1)))
        B = np.pad(B, ((0, 1), (0, 1)))
        return strassen_recursive(A, B, threshold)[:n, :n]
    mid = n // 2
    A11, A12 = A[:mid, :mid], A[:mid, mid:]
    A21, A22 = A[mid:, :mid], A[mid:, mid:]
    B11, B12 = B[:mid, :mid], B[:mid, mid:]
    B21, B22 = B[mid:, :mid], B[mid:, mid:]
    M1 = strassen_recursive(A11 + A22, B11 + B22, threshold)
    M2 = strassen_recursive(A21 + A22, B11, threshold)
    M3 = strassen_recursive(A11, B12 - B22, threshold)
    M4 = strassen_recursive(A22, B21 - B11, threshold)
    M5 = strassen_recursive(A11 + A12, B22, threshold)
    M6 = strassen_recursive(A21 - A11, B11 + B12, threshold)
    M7 = strassen_recursive(A12 - A22, B21 + B22, threshold)
    C = np.empty((n, n), dtype=A.dtype)
    C[:mid, :mid] = M1 + M4 - M5 + M7
    C[:mid, mid:] = M3 + M5
    C[mid:, :mid] = M2 + M4
    C[mid:, mid:] = M1 - M2 + M3 + M6
    return C


def bench(func, A, B, warmup=5, runs=10):
    """Benchmark with proper warmup and statistical reporting."""
    for _ in range(warmup):
        func(A, B)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        C = func(A, B)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    times = np.array(times)
    return {
        "mean": float(np.mean(times)),
        "std": float(np.std(times)),
        "min": float(np.min(times)),
        "max": float(np.max(times)),
        "cv": float(np.std(times) / np.mean(times) * 100),  # coefficient of variation %
        "result": C,
    }


def format_ms(seconds):
    if seconds < 1.0:
        return f"{seconds * 1000:.1f}ms"
    return f"{seconds:.2f}s"


if __name__ == "__main__":
    sizes = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else [512, 1024, 2048, 4096]
    
    print("COM Matrix Multiplication Benchmark")
    print(f"Machine: {os.uname().nodename if hasattr(os, 'uname') else 'unknown'}")
    print(f"NumPy: {np.__version__}, BLAS: {np.show_config.__module__}")
    print(f"Methodology: 5 warmup + 10 timed runs per size")
    print("=" * 100)
    print(f"{'Size':>6} | {'NumPy':>10} | {'Strassen':>10} | {'COM':>10} | {'COM/NP':>8} | {'COM/Str':>9} | {'NP cv%':>6} | {'COM cv%':>7} | {'Error':>9}")
    print("-" * 100)
    
    import os
    
    for n in sizes:
        np.random.seed(42)
        A = np.random.randn(n, n).astype(np.float64)
        B = np.random.randn(n, n).astype(np.float64)
        
        r_np = bench(np.matmul, A, B)
        r_str = bench(lambda a, b: strassen_recursive(a, b, 256), A, B)
        r_com = bench(com_matmul, A, B)
        
        err = float(np.max(np.abs(r_np["result"] - r_com["result"])))
        
        com_vs_np = r_com["mean"] / r_np["mean"]
        com_vs_str = r_com["mean"] / r_str["mean"]
        
        print(f"{n:>6} | {format_ms(r_np['mean']):>10} | {format_ms(r_str['mean']):>10} | "
              f"{format_ms(r_com['mean']):>10} | {com_vs_np:>7.2f}x | {com_vs_str:>8.3f}x | "
              f"{r_np['cv']:>5.1f}% | {r_com['cv']:>6.1f}% | {err:.1e}")
        sys.stdout.flush()
    
    print()
    print("COM/NP  < 1.0 = COM faster than NumPy BLAS")
    print("COM/Str < 1.0 = COM faster than Python recursive Strassen")
    print()
    print("NOTE: Strassen baseline is pure Python recursive. Production BLAS libraries")
    print("implement Strassen in optimised C/Fortran which would be much faster.")

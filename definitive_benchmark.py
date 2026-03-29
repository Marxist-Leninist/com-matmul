"""Definitive COM benchmark — single clean run, no contention."""
import numpy as np
import time, sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from com_matmul import com_matmul

def strassen(A, B, threshold=512):
    n = A.shape[0]
    if n <= threshold: return np.matmul(A, B)
    if n % 2 != 0:
        A = np.pad(A, ((0,1),(0,1))); B = np.pad(B, ((0,1),(0,1)))
        return strassen(A, B, threshold)[:n,:n]
    mid = n // 2
    A11,A12,A21,A22 = A[:mid,:mid],A[:mid,mid:],A[mid:,:mid],A[mid:,mid:]
    B11,B12,B21,B22 = B[:mid,:mid],B[:mid,mid:],B[mid:,:mid],B[mid:,mid:]
    M1=strassen(A11+A22,B11+B22,threshold);M2=strassen(A21+A22,B11,threshold)
    M3=strassen(A11,B12-B22,threshold);M4=strassen(A22,B21-B11,threshold)
    M5=strassen(A11+A12,B22,threshold);M6=strassen(A21-A11,B11+B12,threshold)
    M7=strassen(A12-A22,B21+B22,threshold)
    C=np.empty((n,n));C[:mid,:mid]=M1+M4-M5+M7;C[:mid,mid:]=M3+M5
    C[mid:,:mid]=M2+M4;C[mid:,mid:]=M1-M2+M3+M6
    return C

def bench(func, A, B, warmup=2, runs=5):
    for _ in range(warmup): func(A, B)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter(); C = func(A, B); t1 = time.perf_counter()
        times.append(t1 - t0)
    return np.mean(times), np.min(times), np.std(times), C

print("=" * 100)
print("DEFINITIVE COM BENCHMARK — Clean run, no contention")
print("=" * 100)
print(f"Machine: GETH (Hetzner CX53, 16 vCPU AMD, 30GB RAM)")
print(f"NumPy: {np.__version__}")
print()

print(f"{'Size':>6} | {'NumPy avg':>10} | {'Strassen avg':>12} | {'COM avg':>10} | {'COM/NP':>8} | {'COM/Str':>9} | {'Error':>9} | {'NP std':>8} | {'COM std':>8}")
print("-" * 110)

for n in [512, 1024, 2048, 4096, 6144, 8192]:
    np.random.seed(42)
    A = np.random.randn(n, n)
    B = np.random.randn(n, n)
    
    runs = 5 if n <= 4096 else 3
    
    t_np, tmin_np, std_np, C_np = bench(np.matmul, A, B, warmup=2, runs=runs)
    t_com, tmin_com, std_com, C_com = bench(com_matmul, A, B, warmup=2, runs=runs)
    t_str, tmin_str, std_str, _ = bench(lambda a,b: strassen(a,b,512), A, B, warmup=1, runs=runs)
    
    err = np.max(np.abs(C_np - C_com))
    
    print(f"{n:>6} | {t_np*1000:>8.1f}ms | {t_str*1000:>10.1f}ms | {t_com*1000:>8.1f}ms | {t_com/t_np:>7.2f}x | {t_com/t_str:>8.3f}x | {err:.1e} | {std_np*1000:>6.1f}ms | {std_com*1000:>6.1f}ms")
    sys.stdout.flush()

print()
print("COM/Str < 1.0 = COM is faster than Strassen")
print("COM/NP  < 1.0 = COM is faster than NumPy BLAS")

"""COM Matrix Multiplication Benchmark"""
import numpy as np
import time
import sys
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

def bench(func, A, B, warmup=2, runs=3):
    for _ in range(warmup): func(A, B)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter(); C = func(A, B); t1 = time.perf_counter()
        times.append(t1-t0)
    return np.mean(times), np.min(times), C

if __name__ == "__main__":
    sizes = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else [512, 1024, 2048, 4096]
    
    print("COM Matrix Multiplication Benchmark")
    print("="*90)
    print(f"\n{'Size':>6} | {'NumPy':>9} | {'Strassen':>9} | {'COM':>9} | {'COM/NP':>8} | {'COM/Str':>9} | {'Error':>9}")
    print("-"*75)
    
    for n in sizes:
        np.random.seed(42)
        A = np.random.randn(n, n); B = np.random.randn(n, n)
        t_np,_,C_np = bench(np.matmul, A, B)
        t_str,_,_ = bench(lambda a,b: strassen(a,b,512), A, B)
        t_com,_,C_com = bench(com_matmul, A, B)
        err = np.max(np.abs(C_np - C_com))
        print(f"{n:>6} | {t_np*1000:>7.1f}ms | {t_str*1000:>7.1f}ms | {t_com*1000:>7.1f}ms | {t_com/t_np:>7.2f}x | {t_com/t_str:>8.3f}x | {err:.1e}")
        sys.stdout.flush()

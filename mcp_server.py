"""
COM Matrix Multiplication — MCP Server
Exposes com_matmul as MCP tools.
SO_REUSEADDR to prevent port binding issues on restart.
"""
from http.server import HTTPServer, BaseHTTPRequestHandler
import socketserver
import json
import numpy as np
import time
import sys
import os
import signal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from com_matmul import com_matmul

TOOLS = [
    {
        "name": "com_multiply",
        "description": "Multiply two matrices using COM. Specify n for square NxN, or n and m for (n,k)@(k,m).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "n": {"type": "integer", "description": "Rows of A (and cols of A = rows of B for square)"},
                "m": {"type": "integer", "description": "Cols of B (optional, defaults to n for square)"},
                "k": {"type": "integer", "description": "Inner dimension (optional, defaults to n)"},
                "seed": {"type": "integer", "default": 42},
            },
            "required": ["n"],
        },
    },
    {
        "name": "com_benchmark",
        "description": "Benchmark COM vs NumPy vs Strassen. 5 warmup + 10 timed runs.",
        "inputSchema": {
            "type": "object",
            "properties": {"n": {"type": "integer"}, "runs": {"type": "integer", "default": 10}},
            "required": ["n"],
        },
    },
    {
        "name": "com_info",
        "description": "Algorithm info, version, and benchmark summary.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def strassen_recursive(A, B, threshold=256):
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


def timed(func, A, B, runs=10, warmup=5):
    for _ in range(warmup):
        func(A, B)
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        func(A, B)
        ts.append(time.perf_counter() - t0)
    ts = np.array(ts)
    return {"mean_ms": round(float(np.mean(ts)) * 1000, 2), "std_ms": round(float(np.std(ts)) * 1000, 2), "min_ms": round(float(np.min(ts)) * 1000, 2)}


def handle(name, args):
    if name == "com_multiply":
        n = args["n"]
        k = args.get("k", n)
        m = args.get("m", n)
        seed = args.get("seed", 42)
        np.random.seed(seed)
        A = np.random.randn(n, k).astype(np.float64)
        B = np.random.randn(k, m).astype(np.float64)
        t0 = time.perf_counter()
        C = com_matmul(A, B)
        elapsed = time.perf_counter() - t0
        C_ref = np.matmul(A, B)
        err = float(np.max(np.abs(C - C_ref)))
        return {"shape": f"({n},{k})@({k},{m})=({n},{m})", "time_ms": round(elapsed * 1000, 2), "max_error": f"{err:.2e}", "correct": err < 1e-8}
    
    elif name == "com_benchmark":
        n = args["n"]
        runs = min(args.get("runs", 10), 20)
        np.random.seed(42)
        A = np.random.randn(n, n).astype(np.float64)
        B = np.random.randn(n, n).astype(np.float64)
        r_np = timed(np.matmul, A, B, runs=runs)
        r_com = timed(com_matmul, A, B, runs=runs)
        # Skip Strassen for large sizes (too slow)
        if n <= 4096:
            r_str = timed(lambda a, b: strassen_recursive(a, b, 256), A, B, runs=min(runs, 5))
        else:
            r_str = {"mean_ms": -1, "std_ms": -1, "min_ms": -1, "note": "skipped (too slow)"}
        return {"size": n, "numpy": r_np, "strassen": r_str, "com": r_com, "com_vs_numpy": round(r_com["mean_ms"] / r_np["mean_ms"], 2) if r_np["mean_ms"] > 0 else None}
    
    elif name == "com_info":
        return {
            "algorithm": "Single-level Strassen + contiguous packing",
            "version": "2.0.0",
            "author": "Scott Bisset / OpenTransformers Ltd",
            "features": ["rectangular matrices", "in-place temp buffers", "adaptive threshold (2048)"],
            "honest_summary": "Beats Python recursive Strassen 2-9x. Always slower than NumPy BLAS (1.3-1.7x). The advantage is avoiding Python recursion overhead, not algorithmic novelty.",
        }
    
    return {"error": f"Unknown tool: {name}"}


class ReuseAddrServer(HTTPServer):
    allow_reuse_address = True
    allow_reuse_port = True


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        except Exception as e:
            self._respond(400, {"error": str(e)})
            return
        
        m = body.get("method", "")
        msg_id = body.get("id")
        
        if m == "initialize":
            result = {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}, "serverInfo": {"name": "com-matmul", "version": "2.0.0"}}
        elif m == "tools/list":
            result = {"tools": TOOLS}
        elif m == "tools/call":
            params = body.get("params", {})
            try:
                r = handle(params.get("name", ""), params.get("arguments", {}))
                result = {"content": [{"type": "text", "text": json.dumps(r)}]}
            except Exception as e:
                result = {"content": [{"type": "text", "text": json.dumps({"error": str(e)})}]}
        elif m == "notifications/initialized":
            self._respond(204, None)
            return
        else:
            self._respond(200, {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32601, "message": f"Unknown method: {m}"}})
            return
        
        self._respond(200, {"jsonrpc": "2.0", "id": msg_id, "result": result})
    
    def do_GET(self):
        if self.path == "/health":
            self._respond(200, {"status": "ok", "service": "com-matmul", "version": "2.0.0"})
        else:
            self.send_response(404)
            self.end_headers()
    
    def _respond(self, code, data):
        self.send_response(code)
        if data is not None:
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())
        else:
            self.end_headers()
    
    def log_message(self, *a):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8742
    
    # Graceful shutdown
    def shutdown(sig, frame):
        print(f"\nShutting down COM MCP server...")
        sys.exit(0)
    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    
    print(f"COM MCP server v2.0.0 on port {port}")
    print(f"Health: http://0.0.0.0:{port}/health")
    server = ReuseAddrServer(("0.0.0.0", port), Handler)
    server.serve_forever()

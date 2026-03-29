"""
COM Matrix Multiplication — MCP Server
Exposes com_matmul as MCP tools on port 8742.
"""
from http.server import HTTPServer, BaseHTTPRequestHandler
import json, numpy as np, time, sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from com_matmul import com_matmul
from benchmark import strassen

TOOLS = [
    {"name": "com_multiply", "description": "Multiply two NxN random matrices using COM. Returns timing and correctness.",
     "inputSchema": {"type": "object", "properties": {"n": {"type": "integer"}, "seed": {"type": "integer", "default": 42}}, "required": ["n"]}},
    {"name": "com_benchmark", "description": "Benchmark COM vs NumPy vs Strassen at given size.",
     "inputSchema": {"type": "object", "properties": {"n": {"type": "integer"}, "runs": {"type": "integer", "default": 3}}, "required": ["n"]}},
    {"name": "com_info", "description": "Algorithm info and proven benchmarks.",
     "inputSchema": {"type": "object", "properties": {}}}
]

def timed(func, A, B, runs=3, warmup=1):
    for _ in range(warmup): func(A, B)
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter(); func(A, B); ts.append(time.perf_counter() - t0)
    return round(np.mean(ts) * 1000, 2)

def handle(name, args):
    if name == "com_multiply":
        n, seed = args["n"], args.get("seed", 42)
        np.random.seed(seed); A = np.random.randn(n, n); B = np.random.randn(n, n)
        t0 = time.perf_counter(); C = com_matmul(A, B); t = time.perf_counter() - t0
        err = float(np.max(np.abs(C - np.matmul(A, B))))
        return {"size": n, "time_ms": round(t*1000, 2), "max_error": f"{err:.2e}"}
    elif name == "com_benchmark":
        n, runs = args["n"], args.get("runs", 3)
        np.random.seed(42); A = np.random.randn(n, n); B = np.random.randn(n, n)
        t_np = timed(np.matmul, A, B, runs)
        t_com = timed(com_matmul, A, B, runs)
        r = {"size": n, "numpy_ms": t_np, "com_ms": t_com, "com_vs_numpy": f"{t_com/t_np:.3f}x"}
        if n <= 8192:
            t_str = timed(lambda a, b: strassen(a, b, 512), A, B, runs)
            r["strassen_ms"] = t_str; r["com_vs_strassen"] = f"{t_com/t_str:.3f}x"
        return r
    elif name == "com_info":
        return {"name": "COM Matrix Multiplication", "version": "1.0.0",
                "author": "Scott Bisset / OpenTransformers Ltd",
                "method": "Single-level Strassen + contiguous packing + in-place ops",
                "benchmarks": {"2048": "1.7x faster than Strassen", "4096": "5.7x faster",
                               "6144": "9.4x faster", "8192": "matches NumPy BLAS (0.99x)"}}

class H(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/mcp":
            self.send_response(404); self.end_headers(); return
        body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
        m = body.get("method", "")
        if m == "initialize":
            r = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "com-matmul", "version": "1.0.0"}}
        elif m == "tools/list":
            r = {"tools": TOOLS}
        elif m == "tools/call":
            r = {"content": [{"type": "text", "text": json.dumps(handle(body["params"]["name"], body["params"].get("arguments", {})))}]}
        else:
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(json.dumps({"jsonrpc": "2.0", "id": body.get("id"), "error": {"code": -32601, "message": m}}).encode()); return
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(json.dumps({"jsonrpc": "2.0", "id": body.get("id"), "result": r}).encode())
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(json.dumps({"status": "ok", "service": "com-matmul"}).encode())
        else:
            self.send_response(404); self.end_headers()
    def log_message(self, *a): pass

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8742
    print(f"COM MCP server on port {port}")
    HTTPServer(("0.0.0.0", port), H).serve_forever()

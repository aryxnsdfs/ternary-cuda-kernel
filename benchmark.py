"""
Benchmark: custom ternary CUDA kernel vs the standard dequantize-then-FP16 path.

What it proves:
  1. CORRECTNESS -- the kernel's add/subtract matmul matches a reference float
     matmul of the same ternary weights (exactly; ternary*float is exact).
  2. SPEED / BANDWIDTH -- times the custom kernel against
       (a) PyTorch FP16 matmul (what runtimes actually do today), and
       (b) cuBLAS FP16 GEMM inside the same DLL,
     and reports the weight-memory footprint difference (2-bit vs 16-bit).

Run order:
    bash build.sh        # produces ternary_matmul.dll
    python benchmark.py

The kernel here is a clean, readable tiled GEMM, NOT a cuBLAS-beating monster.
The honest takeaway is the 8x drop in weight memory traffic; raw TFLOP/s against
years-tuned cuBLAS is a separate optimization battle. Numbers are printed as-is.
"""

import ctypes
import os
import time

import numpy as np

from pack import pack_ternary, quantize_to_ternary

DLL_PATH = os.path.join(os.path.dirname(__file__), "ternary_matmul.dll")


def _add_cuda_to_dll_search():
    """Python 3.8+ ignores PATH for DLL dependencies; the ternary DLL needs
    cublas64_*.dll / cudart64_*.dll. Register every CUDA bin we can find."""
    import glob
    roots = [
        os.environ.get("CUDA_PATH", ""),
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA",
    ]
    seen = set()
    for r in roots:
        if not r:
            continue
        for binp in glob.glob(os.path.join(r, "**", "bin"), recursive=True) or [
            os.path.join(r, "bin")
        ]:
            if os.path.isdir(binp) and binp not in seen:
                seen.add(binp)
                try:
                    os.add_dll_directory(binp)
                except OSError:
                    pass


def load_dll():
    if not os.path.exists(DLL_PATH):
        raise SystemExit(f"{DLL_PATH} not found -- run `bash build.sh` first.")
    _add_cuda_to_dll_search()
    dll = ctypes.CDLL(DLL_PATH)
    dll.ternary_matmul.restype = ctypes.c_float
    dll.ternary_matmul.argtypes = [
        ctypes.POINTER(ctypes.c_float),    # X
        ctypes.POINTER(ctypes.c_uint32),   # Wp
        ctypes.POINTER(ctypes.c_float),    # Y
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # M,N,K,iters
    ]
    return dll


def run_ternary(dll, X, Wp, M, N, K, iters):
    Y = np.zeros((M, N), dtype=np.float32)
    ms = dll.ternary_matmul(
        X.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        Wp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        Y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        M, N, K, iters,
    )
    return Y, ms


def main():
    rng = np.random.default_rng(0)
    # FFN-ish projection: [M tokens, K in] @ [N out, K in]^T
    M, K, N = 256, 4096, 4096
    iters = 50

    print(f"problem: Y[{M},{N}] = X[{M},{K}] @ W[{N},{K}]^T   ({iters} iters)\n")

    X = rng.standard_normal((M, K)).astype(np.float32)
    Wf = rng.standard_normal((N, K)).astype(np.float32)
    t = quantize_to_ternary(Wf)              # [N,K] in {-1,0,1}
    Wp = pack_ternary(t)                      # [N,K//16] uint32

    states, counts = np.unique(t, return_counts=True)
    print("ternary weight states:",
          {int(s): int(c) for s, c in zip(states, counts)})

    # ---- custom kernel ----
    dll = load_dll()
    Y_kernel, ms_kernel = run_ternary(dll, X, Wp, M, N, K, iters)

    # ---- correctness vs exact float reference (ternary as float) ----
    Y_ref = X @ t.astype(np.float32).T
    max_abs_err = np.max(np.abs(Y_kernel - Y_ref))
    print(f"\ncorrectness: max|kernel - reference| = {max_abs_err:.3e}", end="  ")
    print("OK" if max_abs_err < 1e-2 else "MISMATCH!")

    # ---- PyTorch FP16 baseline (the path runtimes use today) ----
    torch_ms = None
    try:
        import torch
        dev = torch.device("cuda")
        Xt = torch.from_numpy(X).to(dev, torch.float16)
        Wt = torch.from_numpy(t.astype(np.float32)).to(dev, torch.float16)
        for _ in range(5):  # warmup
            _ = Xt @ Wt.t()
        torch.cuda.synchronize()
        s = time.perf_counter()
        for _ in range(iters):
            _ = Xt @ Wt.t()
        torch.cuda.synchronize()
        torch_ms = (time.perf_counter() - s) / iters * 1e3
    except Exception as e:  # noqa: BLE001
        print(f"(torch FP16 baseline skipped: {e})")

    # ---- cuBLAS FP16 baseline inside the DLL ----
    cublas_ms = None
    if hasattr(dll, "cublas_fp16"):
        dll.cublas_fp16.restype = ctypes.c_float
        dll.cublas_fp16.argtypes = [
            ctypes.POINTER(ctypes.c_uint16),  # Xf (half)
            ctypes.POINTER(ctypes.c_uint16),  # Wf (half)
            ctypes.POINTER(ctypes.c_float),   # Y
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        Xh = X.astype(np.float16).view(np.uint16)
        Wh = t.astype(np.float16).view(np.uint16)
        Yc = np.zeros((M, N), dtype=np.float32)
        cublas_ms = dll.cublas_fp16(
            Xh.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            Wh.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            Yc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            M, N, K, iters,
        )

    # ---- memory footprint of the weights ----
    fp16_bytes = N * K * 2
    packed_bytes = Wp.size * 4
    print("\nweight memory:")
    print(f"  FP16 weights : {fp16_bytes/1024:.1f} KiB")
    print(f"  packed 2-bit : {packed_bytes/1024:.1f} KiB"
          f"   ({fp16_bytes/packed_bytes:.1f}x smaller)")

    print("\ntiming (ms/iter, lower is better):")
    print(f"  custom ternary kernel : {ms_kernel:.4f}")
    if cublas_ms is not None:
        print(f"  cuBLAS FP16 GEMM      : {cublas_ms:.4f}")
    if torch_ms is not None:
        print(f"  PyTorch FP16 matmul   : {torch_ms:.4f}")

    print("\nnote: cuBLAS/PyTorch FP16 are years-tuned tensor-core GEMMs and this")
    print("dense large-M case is COMPUTE-bound, so they win on raw math. Ternary's")
    print("real win is the memory-bound decode case below.")

    benchmark_gemv(dll, rng)


def _bind_gemv(dll):
    dll.ternary_gemv.restype = ctypes.c_float
    dll.ternary_gemv.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    if hasattr(dll, "cublas_fp16_gemv"):
        dll.cublas_fp16_gemv.restype = ctypes.c_float
        dll.cublas_fp16_gemv.argtypes = [
            ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
            ctypes.c_int,
        ]


def _gemv_one(dll, rng, N, K, iters, repeats=3):
    x = rng.standard_normal(K).astype(np.float32)
    Wf = rng.standard_normal((N, K)).astype(np.float32)
    t = quantize_to_ternary(Wf)
    Wp = pack_ternary(t)

    # Take the min over a few repeats: microbenchmarks are noisy under GPU
    # clock boost/throttle, and the fastest run is the cleanest peak-clock
    # estimate (slower runs only ever add throttling / scheduling overhead).
    y = np.zeros(N, dtype=np.float32)
    ms = min(
        dll.ternary_gemv(
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            Wp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            N, K, iters,
        )
        for _ in range(repeats)
    )
    err = float(np.max(np.abs(y - t.astype(np.float32) @ x)))

    cublas_ms = float("nan")
    if hasattr(dll, "cublas_fp16_gemv"):
        xh = x.astype(np.float16).view(np.uint16)
        Wh = t.astype(np.float16).view(np.uint16)
        yc = np.zeros(N, dtype=np.float32)
        cublas_ms = min(
            dll.cublas_fp16_gemv(
                xh.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                Wh.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                yc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                N, K, iters,
            )
            for _ in range(repeats)
        )
    packed_mb = Wp.size * 4 / 1e6
    fp16_mb = N * K * 2 / 1e6
    # effective weight-read bandwidth (GB/s)
    bw_tern = packed_mb / 1e3 / (ms * 1e-3) if ms else 0.0
    bw_cub = fp16_mb / 1e3 / (cublas_ms * 1e-3) if cublas_ms == cublas_ms else 0.0
    return dict(N=N, K=K, ms=ms, cublas_ms=cublas_ms, err=err,
                packed_mb=packed_mb, fp16_mb=fp16_mb,
                bw_tern=bw_tern, bw_cub=bw_cub)


def benchmark_gemv(dll, rng):
    """Batch-1 decode: y[N] = W[N,K] @ x[K]. Memory-bound -> ternary's home turf.

    Both kernels are limited by WEIGHT BYTES pulled from DRAM: cuBLAS reads
    16 bits/weight, the ternary kernel reads 2 bits/weight. We sweep size to
    show the regime transition: at small sizes everything is latency/launch
    bound (neither saturates DRAM, so the 8x byte advantage is hidden); as the
    matrix grows the ternary kernel pulls ahead, approaching the 8x ceiling.
    """
    _bind_gemv(dll)
    print("\n" + "=" * 72)
    print("DECODE (batch=1):  y[N] = W[N,K] @ x[K]    -- memory-bound regime")
    print("=" * 72)
    print("  weights are read once per call; ternary moves 8x fewer bytes.\n")
    hdr = (f"{'N=K':>6} {'FP16 MB':>8} {'pack MB':>8} "
           f"{'tern ms':>8} {'cuBLAS ms':>10} {'speedup':>8} "
           f"{'tern GB/s':>10} {'cuBLAS GB/s':>12} {'err':>9}")
    print(hdr)
    print("-" * len(hdr))
    for n in (2048, 4096, 8192, 12288, 16384):
        r = _gemv_one(dll, rng, n, n, iters=200)
        sp = r["cublas_ms"] / r["ms"] if r["ms"] else float("nan")
        print(f"{n:>6} {r['fp16_mb']:>8.0f} {r['packed_mb']:>8.0f} "
              f"{r['ms']:>8.3f} {r['cublas_ms']:>10.3f} {sp:>7.2f}x "
              f"{r['bw_tern']:>10.0f} {r['bw_cub']:>12.0f} {r['err']:>9.1e}")
    print("\nreading the table: speedup climbs with size as the ternary kernel")
    print("enters the bandwidth-bound regime. The 2-bit weights cap the win at")
    print("~8x; small layers stay launch/latency-bound where the gap is hidden.")


if __name__ == "__main__":
    main()

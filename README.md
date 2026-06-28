# Ternary CUDA kernel — real 1.58-bit math, not fake 1.58-bit speed

Research project: a custom CUDA kernel that multiplies by `{-1, 0, +1}` weights
**without ever expanding them to FP16**.

Today's runtimes (PyTorch, llama.cpp) store 1.58-bit ternary weights compactly to
save VRAM, then unpack them back to FP16 in SRAM right before the matmul and run
ordinary float math. You get the memory savings but **none of the promised
speed** — you're still doing heavy FP16 math under the hood. This kernel keeps the
weights packed at 2 bits all the way into the math and turns the inner product
into adds and subtracts:

```
code 0b00 ( 0): contribute nothing
code 0b01 (+1): += x
code 0b10 (-1): -= x       (branchless: acc += x * ((c & 1) - ((c >> 1) & 1)))
```

> **Note on scope.** This repository shares the research, the measurement
> methodology, and the reproducible results. The optimized CUDA kernel source
> (`ternary_matmul.cu`) and its build harness are **not included** — they are the
> core of an ongoing project. Happy to discuss the approach in detail; reach out.

## What's here

| File           | What it does |
|----------------|--------------|
| `pack.py`      | Quantize float weights to ternary and **bit-pack** 16 weights into one `uint32` (2 bits each). Round-trip tested. This is the data format the kernel consumes. |
| `benchmark.py` | The measurement harness: loads the compiled kernel via **ctypes**, checks correctness against a reference matmul, and times it against cuBLAS FP16 and PyTorch FP16. (Requires the proprietary compiled kernel to run end-to-end; included here to document methodology.) |

## The idea, in four pieces

1. **Bit-packing** — `pack.py`. `{-1,0,+1}` → 2-bit codes, 16 per `uint32`, layout
   `[N, K/16]`. 8x smaller than FP16 (16 bits → 2 bits per weight).
2. **CUDA kernel** — reads packed `uint32`s, decodes with shifts/masks inside
   registers, accumulates with add/sub. No FP16 weights ever touch the math units.
   *(Source withheld.)*
3. **Bridge** — `benchmark.py` calls the compiled kernel from Python via **ctypes**
   (decoupled from the framework's CUDA ABI; lets PyTorch still serve as the FP16
   baseline in the same process).
4. **Benchmark / proof** — wall-clock + effective DRAM bandwidth, plus a standalone
   binary target for Nsight Compute clock-cycle profiling.

## Results (measured on NVIDIA RTX 3060, 12 GB, CUDA 11.8)

### Memory footprint — deterministic 8x

```
FP16 weights : 16 bits/weight
packed 2-bit :  2 bits/weight   -> 8.0x smaller (verified in pack.py / benchmark.py)
```

### Batch-1 decode (`y = W @ x`) — the memory-bound regime where ternary wins

The autoregressive inference case: one token at a time, weights read once and
never reused, so the GPU is bound by **how many weight bytes it pulls from DRAM**.
cuBLAS must read 16 bits/weight; this kernel reads 2. (min-of-3 runs)

```
   N=K  FP16 MB  pack MB  tern ms  cuBLAS ms  speedup  tern GB/s  cuBLAS GB/s
  2048        8        1    0.019      0.057    2.94x         54          148
  4096       34        4    0.070      0.167    2.38x         60          200
  8192      134       17    0.278      0.560    2.02x         60          240
 12288      302       38    0.543      1.288    2.37x         70          234
 16384      537       67    0.891      2.070    2.32x         75          259
```

The custom ternary GEMV beats cuBLAS FP16 by **2.0–2.9x**, with the gap widening
as the kernel enters the bandwidth-bound regime. Correctness: `max|kernel −
reference|` ≤ 2e-4 (ternary × float is exact; residual is FP32 accumulation order).

### Dense large-batch GEMM (`Y = X @ Wᵀ`) — where it does NOT win

For a fat, compute-bound GEMM (`M=256, N=K=4096`), cuBLAS uses tensor cores and
wins by ~25x. Expected and honest: dense GEMM is compute-bound, tensor cores are
purpose-built silicon. Ternary's advantage is **memory, not raw FLOPs**.

## Honest analysis (read before quoting a number)

- **The 8x is a memory bound, not a wall-clock guarantee.** Packing gives a hard
  8x reduction in weight bytes and VRAM. Turning that fully into 8x wall-clock
  needs the workload to be bandwidth-bound *and* the kernel to saturate DRAM.
- **The kernel reaches ~75 GB/s of effective weight bandwidth; cuBLAS ~250 GB/s.**
  cuBLAS is a vendor GEMM tuned over years. We still win the decode case because
  we move 8x fewer bytes — the realized ~2.4x (not 8x) shows there's headroom
  (vectorized loads, FP16 activation staging, higher occupancy).
- **Small layers stay latency/launch-bound**, so the byte advantage hides there.
  The win appears once the matrix is large enough to be DRAM-bound.
- **Where ternary actually pays off:** fitting a bigger model in 12 GB (capacity),
  and memory-bound single-stream decode (bandwidth) — exactly the table above.
  Not throughput-oriented, large-batch prefill.

## Profiling with Nsight Compute

The standalone kernel binary runs the kernel in isolation for profiling:

```bash
ncu --set full ./ternary_matmul.exe
# key sections: "Memory Workload Analysis" (DRAM bytes, % of peak bandwidth),
#               "Scheduler/Warp State" (stall reasons), "Occupancy".
```

Comparing DRAM bytes read against an FP16 GEMM of the same shape shows the 8x drop
in weight traffic directly in the profiler.

---

© 2026. Research shared for discussion. Core kernel implementation is proprietary
— all rights reserved.

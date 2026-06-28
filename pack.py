"""
Bit-packing for 1.58-bit ternary weights.

A ternary weight is one of {-1, 0, +1}. Stored naively that wastes a whole
byte (or worse, an FP16) per weight. We only need 2 bits to name three states,
so we squeeze 16 ternary weights into a single 32-bit integer:

    code map:   0 -> 0b00      (multiply by 0  -> ignore)
               +1 -> 0b01      (multiply by +1 -> add)
               -1 -> 0b10      (multiply by -1 -> subtract)

    weight i of a group of 16 lives in bits [2*i, 2*i+1] of the uint32.

The packed layout for a weight matrix W of shape [N, K] (N output neurons,
K input features, K a multiple of 16) is [N, K // 16] uint32. Row n holds the
ternary fan-in of output neuron n, 16 weights per word, contiguous in k.

This is the format the CUDA kernel in ternary_matmul.cu consumes: it pulls one
uint32, peels off 16 two-bit codes with shifts + masks, and turns the matmul
into adds and subtracts -- no FP16 weights ever materialize.
"""

import numpy as np

WEIGHTS_PER_WORD = 16  # 16 * 2 bits = 32 bits


def quantize_to_ternary(W: np.ndarray, thresh_frac: float = 0.5) -> np.ndarray:
    """Float weight matrix -> ternary {-1,0,+1}, BitNet-style.

    Center, take per-matrix scale = mean(|W|), keep sign of weights whose
    magnitude clears thresh_frac * scale, zero the rest. Mirrors the
    BitLinear quantizer in the repo's bitnet.py, but as plain numpy.
    """
    W = W.astype(np.float32)
    W = W - W.mean()
    scale = np.abs(W).mean()
    t = np.sign(W)
    t[np.abs(W) <= thresh_frac * scale] = 0.0
    return t.astype(np.int8)


def pack_ternary(t: np.ndarray) -> np.ndarray:
    """Ternary int matrix [N, K] (values in {-1,0,1}) -> packed uint32 [N, K//16].

    K must be a multiple of 16.
    """
    if t.ndim != 2:
        raise ValueError("expected 2D weight matrix")
    N, K = t.shape
    if K % WEIGHTS_PER_WORD != 0:
        raise ValueError(f"K={K} must be a multiple of {WEIGHTS_PER_WORD}")

    # {-1,0,1} -> {2,0,1} code, as uint32 so shifts don't overflow.
    codes = np.zeros_like(t, dtype=np.uint32)
    codes[t == 1] = 1
    codes[t == -1] = 2

    codes = codes.reshape(N, K // WEIGHTS_PER_WORD, WEIGHTS_PER_WORD)
    shifts = (2 * np.arange(WEIGHTS_PER_WORD, dtype=np.uint32))  # 0,2,4,...,30
    packed = (codes << shifts).sum(axis=2, dtype=np.uint32)
    return np.ascontiguousarray(packed, dtype=np.uint32)


def unpack_ternary(packed: np.ndarray, K: int) -> np.ndarray:
    """Inverse of pack_ternary: packed uint32 [N, K//16] -> ternary int8 [N, K]."""
    N = packed.shape[0]
    shifts = (2 * np.arange(WEIGHTS_PER_WORD, dtype=np.uint32))
    codes = (packed[:, :, None] >> shifts) & np.uint32(3)  # [N, K//16, 16]
    codes = codes.reshape(N, K)
    t = np.zeros((N, K), dtype=np.int8)
    t[codes == 1] = 1
    t[codes == 2] = -1
    return t


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    N, K = 8, 32
    W = rng.standard_normal((N, K)).astype(np.float32)
    t = quantize_to_ternary(W)
    packed = pack_ternary(t)
    back = unpack_ternary(packed, K)
    assert np.array_equal(t, back), "pack/unpack round-trip mismatch"
    print("pack/unpack round-trip OK")
    print(f"ternary states present: {sorted(np.unique(t).tolist())}")
    print(f"shape {t.shape} -> packed {packed.shape} ({packed.dtype})")
    raw_bits = N * K * 16          # if stored as FP16
    packed_bits = packed.size * 32
    print(f"FP16 bits: {raw_bits}  packed bits: {packed_bits}  "
          f"ratio: {raw_bits / packed_bits:.1f}x smaller")

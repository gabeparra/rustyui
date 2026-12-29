"""Ahead-of-time compiler for the optional sm_89 SDXL feed-forward projection.

The compiler runs without a GPU or checkpoint. Inference loads the embedded
CUDA modules and needs no Python runtime.
The Rust launch geometry comes from the same compilation as the GPU module.
"""
import re
import sys
from pathlib import Path

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit(do_not_specialize=["M"])
def geglu(
    X, W, Bias, Y, Lut, M, K: tl.constexpr, N: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr,
):
    # Visit a group of row tiles per column before moving to the next
    # group. Only M has a partial tile, including in the last group.
    pid = tl.program_id(0)
    row_tiles = tl.cdiv(M, BM)
    col_tiles = tl.cdiv(N, BN)
    first = (pid // (GROUP * col_tiles)) * GROUP
    count = tl.minimum(row_tiles - first, GROUP)
    row = first + pid % count
    col = (pid % (GROUP * col_tiles)) // count
    m = row * BM + tl.arange(0, BM)
    n = col * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    x_ptr = X + m[:, None] * K + k[None, :]
    w_ptr = W + n[None, :] * K + k[:, None]
    value = tl.full((BM, BN), 0.0, tl.float32)
    gate = tl.full((BM, BN), 0.0, tl.float32)
    for _ in range(0, K // BK):
        x = tl.load(x_ptr, mask=m[:, None] < M, other=0.0)
        a = tl.load(w_ptr)
        b = tl.load(w_ptr + N * K)
        value = tl.dot(x, a, value)
        gate = tl.dot(x, b, gate)
        x_ptr += BK
        w_ptr += BK
    # Preserve cuBLASLt's half rounding after bias, then RustyUI's
    # device-specific GELU rounding before the final multiplication.
    a16 = (value + tl.load(Bias + n)[None, :].to(tl.float32)).to(tl.float16)
    b16 = (gate + tl.load(Bias + N + n)[None, :].to(tl.float32)).to(tl.float16)
    activation = tl.load(Lut + b16.to(tl.uint16, bitcast=True).to(tl.int32))
    result = (a16.to(tl.float32) * activation.to(tl.float32)).to(tl.float16)
    tl.store(Y + m[:, None] * N + n[None, :], result, mask=m[:, None] < M)


# Width, row tile, column tile, reduction tile, row group size.
TILES = (
    (1280, 64, 64, 32, 16),
    (1280, 128, 32, 32, 8),
    (640, 128, 64, 32, 8),
)


def compile_tile(folder, width, bm, bn, bk, group):
    if width % bk or (4 * width) % bn:
        raise ValueError("K and N require complete tiles")
    config = dict(K=width, N=4 * width, BM=bm, BN=bn, BK=bk, GROUP=group)
    signature = dict.fromkeys(("X", "W", "Bias", "Y", "Lut"), "*fp16")
    signature.update(M="i32", **dict.fromkeys(config, "constexpr"))
    if list(signature) != geglu.arg_names:
        raise ValueError("unexpected GEGLU arguments")
    src = ASTSource(
        fn=geglu,
        signature=signature,
        constexprs=config,
        attrs={(i,): [["tt.divisibility", 16]] for i in range(5)},
    )
    module = triton.compile(
        src,
        target=GPUTarget("cuda", 89, 32),
        options=dict(num_warps=4, num_stages=3),
    )
    meta = module.metadata
    if (meta.name != "geglu" or meta.num_warps != 4 or meta.num_ctas != 1
            or meta.global_scratch_size or getattr(meta, "profile_scratch_size", 0)
            or not 0 <= meta.shared <= 48 * 1024):
        raise ValueError(f"unexpected GEGLU launch requirements {meta}")
    # Two trailing CUDA pointers are reserved for scratch. Both must be
    # unused so the Rust launcher can pass null for them during replay.
    decl = module.asm["ptx"].split(".entry geglu(")[1].split(")")[0]
    params = re.findall(r"\.param\s+\.(u\d+)", decl)
    if params != ["u64"] * 5 + ["u32", "u64", "u64"]:
        raise ValueError(f"unexpected GEGLU ABI {decl}")
    name = f"geglu_{width}_{bm}x{bn}_g{group}"
    (folder / (name + ".cubin")).write_bytes(module.asm["cubin"])
    return (
        f'const {name.upper()}: Plan = Plan {{ key: "{name}", width: {width}, '
        f'bytes: include_bytes!(concat!(env!("OUT_DIR"), "/{name}.cubin")), '
        f'bm: {bm}, bn: {bn}, shared: {meta.shared} }};\n'
    )


if __name__ == "__main__":
    if triton.__version__ != "3.6.0":
        raise RuntimeError("fused-geglu needs Triton 3.6.0 at build time")
    destination = Path(sys.argv[1])
    plans = "".join(compile_tile(destination, *tile) for tile in TILES)
    (destination / "geglu_plans.rs").write_text(plans)

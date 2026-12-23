"""Job-local shim (put this directory on PYTHONPATH): shrink the tile of vLLM's 2D Triton attention
kernel when it needs more shared memory than the GPU has.

Turing (sm_75, midway3-0282) has 64 KB of shared memory per block. For Gemma 4's 512-wide
global-attention heads vLLM 0.35.0 picks a 32-token tile for prompt processing, which needs 96 KB, so
the server dies in warmup (job 65756136). Triton does not use tensor cores on sm_75: it widens fp16
operands to fp32 in shared memory, so the peak is head x 4 B x (BLOCK_M + tile) = 512 x 4 x (16 + 32).
A 16-token tile needs exactly 64 KB. num_stages and num_warps do not change this requirement.
The tile only sets how many keys each loop step covers: same attention, up to rounding.
vLLM main makes the same change for capability < 8.0 (PR #60317, merged 2026-12-17; not in 0.35.0 or
0.36.0rc1). Drop this shim once the installed vLLM has _select_gemma_cuda_hd512_config.
Triton raises OutOfResources before launching the kernel, so a retry never runs it twice.
Only the 2D path (IS_3D false) is touched: the 3D path shares its tile with reduce_segments.
"""
import sys

try:
    from triton.runtime.errors import OutOfResources
    from triton.runtime.jit import JITFunction
except ImportError:
    JITFunction = None

if JITFunction is not None:
    _run = JITFunction.run
    _tiles = {}  # launch shape -> tile that fits
    _SHAPE = ("HEAD_SIZE_PADDED", "TILE_SIZE", "BLOCK_M", "BLOCK_SIZE", "USE_TD")

    def run(self, *args, **kwargs):
        if (getattr(self, "__name__", "") != "kernel_unified_attention"
                or kwargs.get("IS_3D") or not kwargs.get("TILE_SIZE")):
            return _run(self, *args, **kwargs)
        key = tuple(kwargs.get(k) for k in _SHAPE)
        tile = _tiles.get(key, kwargs["TILE_SIZE"])
        while True:
            try:
                out = _run(self, *args, **{**kwargs, "TILE_SIZE": tile})
            except OutOfResources as err:
                if "shared memory" not in str(err) or tile <= 16:  # Triton dots need an inner size of at least 16 in fp16
                    raise
                print(f"[triton-tile-shim] {dict(zip(_SHAPE, key))}: tile {tile} -> {tile // 2} ({err})",
                      file=sys.stderr, flush=True)
                tile //= 2
                continue
            _tiles[key] = tile
            return out

    JITFunction.run = run

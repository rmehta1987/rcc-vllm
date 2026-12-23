"""Job-local shim (put this directory on PYTHONPATH): shrink the tile of vLLM's 2D Triton attention
kernel when it needs more shared memory than the GPU has.

Turing (sm_75, midway3-0282) has 64 KB of shared memory per block. For Gemma 4's 512-wide
global-attention heads vLLM 0.35.0 picks a 32-token tile for prompt processing, which needs 96 KB in
fp16 (16 KB query + 16 KB output + 2 x 32 KB key/value), so the server dies in warmup (job 65756136).
A 16-token tile needs exactly 64 KB. num_stages does not change this requirement (tested).
The tile only sets how many keys each loop step covers, so the attention computed is the same.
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
                if "shared memory" not in str(err) or tile <= 8:
                    raise
                print(f"[triton-tile-shim] {dict(zip(_SHAPE, key))}: tile {tile} -> {tile // 2} ({err})",
                      file=sys.stderr, flush=True)
                tile //= 2
                continue
            _tiles[key] = tile
            return out

    JITFunction.run = run

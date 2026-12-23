"""Time vLLM's real 2D Triton attention kernel on one GPU for different tile/warps/stages, and check
each output against a plain fp32 reference. Shapes are Gemma 4 31B at TP=4 (8 query heads, 1 or 4 KV heads)."""
import statistics, sys, time
import torch
from triton.runtime.jit import JITFunction
over, base = {}, JITFunction.run
def run(self, *a, **k):
    if self.__name__ == "kernel_unified_attention":
        assert not k["IS_3D"]
        k.update(over)
    return base(self, *a, **k)
JITFunction.run = run
import vllm.v1.attention.ops.triton_unified_attention as U
dev, BS, NQ = "cuda", 128, 8
def make(hd, nkv, L, sw):
    torch.manual_seed(0); nb = L // BS
    kv = (torch.randn(nb, nkv, BS, 2 * hd, device=dev) * 0.2).half().transpose(1, 2)
    k, v = kv.split(hd, -1); q = (torch.randn(L, NQ, hd, device=dev) * 0.2).half()
    i = lambda *x: torch.tensor(x, dtype=torch.int32, device=dev)
    s = torch.ones(1, nkv, device=dev); bt = torch.randperm(nb, device=dev).int()[None]
    def call():
        out = torch.zeros_like(q)
        U.unified_attention(q=q, k=k, v=v, out=out, cu_seqlens_q=i(0, L), max_seqlen_q=L, seqused_k=i(L),
            max_seqlen_k=L, softmax_scale=1.0, causal=True, window_size=(sw - 1, 0) if sw else (-1, -1),
            block_table=bt, softcap=0, q_descale=None, k_descale=s, v_descale=s)
        return out
    def ref():
        K = k[bt[0].long()].reshape(L, nkv, hd).float(); V = v[bt[0].long()].reshape(L, nkv, hd).float()
        p = torch.arange(L, device=dev); m = p[None] > p[:, None]
        if sw: m |= p[None] <= p[:, None] - sw
        o = []
        for h in range(NQ):
            g = h * nkv // NQ
            o.append((q[:, h].float() @ K[:, g].T).masked_fill_(m, float("-inf")).softmax(-1) @ V[:, g])
        return torch.stack(o, 1)
    return call, ref
C = lambda t, w, s: dict(TILE_SIZE=t, num_warps=w, num_stages=s)
cases = [(512, 1, 0, [C(16,4,3), C(16,8,3), C(16,4,1), C(16,8,1)]),
         (256, 4, 1024, [C(32,4,3), C(16,4,3), C(32,8,3)])]
for hd, nkv, sw, cfgs in cases:
    for L in (2048, 8192):
        call, ref = make(hd, nkv, L, sw); want = ref(); t = {n: [] for n in range(len(cfgs))}; err = {}
        for r in range(22):
            for n in (t if r % 2 else reversed(t)):
                over.clear(); over.update(cfgs[n]); torch.cuda.synchronize(); t0 = time.perf_counter()
                out = call(); torch.cuda.synchronize(); dt = time.perf_counter() - t0
                if r >= 2: t[n].append(dt * 1e3)
                elif r == 0: err[n] = ((out.float() - want).abs().max() / want.abs().max()).item()
        b = statistics.median(t[0])
        for n, c in enumerate(cfgs):
            m = statistics.median(t[n])
            print(f"head={hd} len={L} {c} median={m:.2f}ms ({(m/b-1)*100:+.1f}%) spread={min(t[n]):.2f}-{max(t[n]):.2f} relerr={err[n]:.1e}", flush=True)

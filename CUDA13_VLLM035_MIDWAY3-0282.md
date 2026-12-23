# CUDA 13 and vLLM 0.35.0 on midway3-0282

Date: 2026-12-16. Status: partly tested. Items not yet tested are marked.

## 1. Summary

Node midway3-0282 has four Quadro RTX 6000 cards and the only NVIDIA driver on the cluster that supports CUDA 13.0. On 2026-12-10 we ran vLLM 0.26.0 on it with two software stacks (CUDA 12.9 and CUDA 13.0). Both ran on the new driver. The CUDA 13.0 stack was not faster than the CUDA 12.9 stack. We found one software version problem and one bug in our own test script. vLLM 0.27 and later need CUDA 13, so only this node can run them. On 2026-12-16 we built a vLLM 0.35.0 environment for this node. The first test with it passed for both Qwen3-4B (1 GPU) and Qwen3.8-27B (4 GPUs). Qwen3-4B ran 5-8% slower than under 0.26.0. Qwen3.8-27B was first 15-21% slower under load because our `--gpu-memory-utilization 0.90` setting kept its conversation memory too small. With that setting removed (job 65287541) it was 2-7% faster than under 0.26.0 and held 16% more context. In an agent-style test (section 9), reusing cached prompt text in 64-token steps instead of 832 cut re-read prompt tokens by 20% and time to first token by 12% while sessions fit in GPU memory; the CPU-memory tier did not start because our Python build lacks `os.memfd_create` (fix prepared). The card has no FP4, FP8 or bfloat16 math, so 4-bit weights save memory but not compute time. On 2026-12-22 Gemma-4-31B QAT 4-bit ran on 2 and 4 GPUs after a workaround for an attention-kernel memory limit. It scored 70.0% on the coding test in float16, but was 35-61% slower than Qwen3.8-27B under load (section 7). Section 8 gives user-count estimates; most are not measurements.

## 2. The node and the driver

| Item | Value |
|---|---|
| Node | midway3-0282 |
| GPUs | 4x Quadro RTX 6000, 24 GB each (23.46 GiB usable) |
| Generation | Turing, compute capability 7.5 (sm_75) |
| Number format | No bfloat16, so models run in float16 ("half") |
| Driver | 580.178.04 (installed 2026-12-04), supports CUDA 13.0 |
| Rest of cluster | Driver 535, CUDA 12.2 |
| Linux kernel | 4.18.0-305.3.1.el8.x86_64, CentOS 8.4.2105. Same as all 554 compute nodes that report a kernel to Slurm (checked 2026-12-16 with `uname -r` inside job 65284788 and with `scontrol show node`). Only the NVIDIA driver changed. |
| Access | Only under the user's explicit exception, Slurm reservation mehta5_206 (partition gpu, qos gpu, account rcc-staff) |
| Billing | Ignored for these tests |

After the driver install, the node's Slurm daemon was not running. The node showed DOWN "Not responding" from 2026-12-10 09:55. It came back at 2026-12-10 17:15, and the queued jobs then ran.

## 3. What we tested with vLLM 0.26.0 (Dec 10)

Two environments, both on the new driver:

- cu129: vLLM 0.26.0, torch 2.11 for CUDA 12.9, transformers 5.14.1.
- cu130: vLLM 0.26.0, torch 2.11 for CUDA 13.0, transformers 5.26.0.

| Job | What | Result |
|---|---|---|
| 64539361 | cu129: Qwen3-4B on 1 GPU, Qwen3.8-27B on 4 GPUs | Both served and answered the test coding question correctly |
| 64539533 | cu130: same two models | 4B passed. 27B failed at startup |
| 64541022 | Full test suite | Most parts finished. The job then hung and was killed at the 6 h time limit |

### Measured: Qwen3.8-27B, float16, split over 4 GPUs, 64 requests at once (job 64539361)

"Split over 4 GPUs" is called tensor parallel: each layer's math is divided among the GPUs.

| Workload (tokens in / out) | Output tokens/s, total | Other |
|---|---|---|
| 2048 / 8 (mostly reading) | 6.35 | Mean time to first token 66.5 s; about 1,600 input tokens/s for the node |
| 64 / 1024 (mostly writing) | 565.5 | 95 ms per token per user, about 10.5 tokens/s per user |
| 1024 / 512 (balanced) | 364.1 | 147 ms per token per user |

Memory for 27B: weights 13.11 GiB per GPU. 3.55 GiB per GPU is left for conversation memory (the KV cache). That holds 180,224 tokens, which is 11 users at 16K tokens of context.

Memory for Qwen3-4B on 1 GPU: weights 7.56 GiB, 92,896 tokens of conversation memory (5.67 users at 16K).

### Measured: suite (job 64541022), Qwen3-4B, 1 GPU, three repeats

| Test | cu129 | cu130 |
|---|---|---|
| 1024 in / 512 out, tok/s | 311.8-311.9 | 311.8-311.8 |
| 64 in / 1024 out, tok/s | 709.6-709.8 | 709.6-710.0 |

- Without CUDA graphs (a launch-time speed feature): 312.9 and 707.2 tok/s. No difference.
- GPU-to-GPU transfer (all-reduce) peaked at about 9.7 GB/s. The 4 GPUs talk over PCIe.
- One model split over 2 GPUs: 535.8 tok/s with vLLM's own all-reduce, 529.1 with NCCL. About the same.
- Four separate one-GPU servers at once: each 312 tok/s, the same as one alone.

Conclusion: on this card the new driver gives compatibility (CUDA 13 software runs), not more speed.

## 4. Problems found

1. The cu130 27B failure was not the driver. vLLM crashed at startup while testing the model's image input path: "Found 1 <|image_pad|> tokens in the text but no images were passed". The cause is transformers 5.26.0 in the cu130 env. The cu129 env has 5.14.1 and works. vLLM 0.35.0 itself requires transformers below 5.26.0.
2. The suite hang is a bug in our script tools/cuda-update-test-suite.sbatch. In the "share" part (line 185, same pattern at line 208 in "coloc"), a bare `wait` also waits for the vLLM servers running in the background. They never exit. The job sat idle from about 20:05 to 00:22. These parts never ran: share-dp4 and share-tp4 (one endpoint split different ways), coloc (two servers on one GPU), and sleep. Not fixed yet.

## 5. The new vLLM 0.35.0 environment

### Why

The latest vLLM on PyPI is 0.35.0 (released 2026-12-08). We were on 0.26.0. Releases come about every two weeks. vLLM 0.27 and later need CUDA 13; 0.35.0 pins torch 2.14.0 and CUDA 13 libraries. Only midway3-0282 has a driver that can run them. So this environment is for this node only. The cu129 and cu130 0.26.0 environments were not changed. Production does not use the new one.

### Check before building

We checked that the 0.35.0 package still contains code compiled for this GPU (sm_75): 63 core GPU kernels and 24 mixture-of-experts kernels. FlashAttention-2 is built only for newer GPUs (sm_80 and up), so attention runs on the Triton backend. That is also what happened under 0.26.0.

### What is in it

Path: `/project/rcc/mehta5/conda-envs/vllm-serve-0282-v0350` (9.6 GB).

| Package | Version |
|---|---|
| vLLM | 0.35.0 |
| torch | 2.14.0+cu130 (CUDA 13.0), lists sm_75 among its targets |
| transformers | 5.25.1 |
| flashinfer | 0.7.6.post1 |
| triton | 3.8.0 |

`pip check` reports no broken requirements.

### How it was built

Run on a login node. It needs internet; compute nodes are offline.

```bash
bash tools/build_vllm_0282_env.sh 0.35.0
```

### How to use it

```bash
sbatch --reservation=mehta5_206 --export=ALL,ENV_KIND=v035 tools/cuda-update-test.sbatch
```

Code is on git branch `worktree-vllm035-0282-env` (pushed to the user's fork, origin), commit 1d245d2. It adds `tools/build_vllm_0282_env.sh` and an `ENV_KIND=v035` option in `tools/cuda-update-test.sbatch`.

### First results (job 65284788)

| Test | Result |
|---|---|
| Qwen3-4B, 1 GPU | PASSED (served and answered correctly) |
| Qwen3.8-27B, 4 GPUs | PASSED (served and answered correctly). The 0.26.0 cu130 env failed on this model. |

The job finished in 46 minutes (COMPLETED).

Qwen3-4B speed, same node, same settings (float16, 0.90 memory limit, 64 requests at once), one run each:

| Workload (tokens in / out) | 0.26.0 (job 64539361) | 0.35.0 (job 65284788) | Change |
|---|---|---|---|
| 64 / 1024, output tokens/s | 709.3 | 672.8 | -5.1% |
| 64 / 1024, ms per token per user (median) | 89.9 | 94.7 | +5.3% |
| 2048 / 8, output tokens/s | 7.43 | 7.07 | -4.8% |
| 2048 / 8, mean time to first token | 54.9 s | 57.6 s | +4.9% |
| 1024 / 512, output tokens/s | 307.1 | 282.8 | -7.9% |

On this small model and card, 0.35.0 is 5-8% slower. The suite's repeated runs under 0.26.0 varied by about 0.1%, so this is larger than run-to-run noise, but it is one run. The cause is not known.

Qwen3.8-27B speed, split over 4 GPUs, same settings, one run each:

| Workload (tokens in / out) | 0.26.0 (job 64539361) | 0.35.0 (job 65284788) | Change |
|---|---|---|---|
| 2048 / 8, output tokens/s | 6.35 | 6.40 | +0.8% |
| 2048 / 8, mean time to first token | 66.5 s | 65.7 s | -1.2% |
| 64 / 1024, output tokens/s | 565.5 | 445.7 | -21.2% |
| 64 / 1024, mean time to first token | 5.5 s | 33.7 s | 6.1x longer |
| 64 / 1024, ms per token per user (median) | 95.1 | 81.7 | -14% (faster) |
| 1024 / 512, output tokens/s | 364.1 | 310.4 | -14.7% |
| 1024 / 512, mean time to first token | 13.9 s | 42.0 s | 3.0x longer |
| 1024 / 512, ms per token per user (median) | 147.0 | 115.6 | -21% (faster) |

Why the 27B is slower overall: under 0.26.0 the server ran all 64 requests at once, with no requests pushed out. Under 0.35.0 it ran at most 24 at once, with 40 waiting, and it repeatedly pushed running requests out of memory to make room (the log reports up to 24 of these "preemptions" per 10-second interval). Each running request was faster per token. The total was lower because fewer requests ran at once and the rest waited.

The cause is how 0.35.0 sizes the conversation memory (KV cache). Since 0.34 it starts small and is meant to grow on demand. In this run it was set to 2.50 GiB at startup ("Extended KV cache to 196 blocks") and the log shows no later growth, although about 5.75 GiB per GPU was free after warmup. Our scripts still pass `--gpu-memory-utilization 0.90`. The 0.34 release notes say this setting should usually be removed. Untested hypothesis: the 0.90 setting, or this model's mixed cache layout, stops the cache from growing. The startup figure of 110,733 tokens (6.76 users at 16K) is therefore not comparable with the 180,224 tokens reported by 0.26.0, and should not be used for user estimates yet.

### Rerun without the memory setting (job 65287541)

Same 27B test under 0.35.0, with `--gpu-memory-utilization` left out (`GPU_MEM_UTIL=none`), so vLLM sizes the conversation memory itself. The hypothesis above was correct.

| Workload (tokens in / out) | 0.26.0 (64539361) | 0.35.0 at 0.90 (65284788) | 0.35.0, no setting (65287541) | 0.35.0 no setting vs 0.26.0 |
|---|---|---|---|---|
| 2048 / 8, output tokens/s | 6.35 | 6.40 | 6.48 | +2.0% |
| 64 / 1024, output tokens/s | 565.5 | 445.7 | 584.2 | +3.3% |
| 64 / 1024, mean time to first token | 5.5 s | 33.7 s | 3.7 s | -32% |
| 1024 / 512, output tokens/s | 364.1 | 310.4 | 387.6 | +6.5% |
| 1024 / 512, mean time to first token | 13.9 s | 42.0 s | 7.0 s | -50% |
| Conversation memory | 3.55 GiB/GPU, 180,224 tokens | 2.50 GiB, 110,733 tokens | 4.72 GiB, 209,602 tokens | +16% tokens |
| Users at 16K context | 11.0 | 6.8 | 12.8 | |
| Requests running at once (of 64) | 64 | 24 | 64 | |

With the setting removed, 0.35.0 ran all 64 requests at once and was faster than 0.26.0 on every test. The log still reports 36 preemptions over the whole run, against none under 0.26.0; their cost is already in the numbers above. Conclusion: when using vLLM 0.35.0, do not pass `--gpu-memory-utilization` unless the GPU is shared with another process.

## 6. What vLLM 0.35.0 changes for this node

These come from the release notes for 0.27.0 through 0.35.0. We have not measured them on this node unless stated.

Useful here:

- Qwen3.5-family models (Qwen3.8-27B and Qwen3.6-35B-A3B use this design) are faster. In 0.34, CUDA graphs work without torch.compile, with 3.0-8.8% lower time per token on NVIDIA cards. Part of prompt processing is fused, 1.16-1.50x.
- Better reuse of already-processed prompt text for these models (0.35: 3 prompt passes reduced to 1 when resuming from cache). This helps coding tools that resend the same long context.
- Suffix decoding is built in (0.34). It guesses several next tokens from text already seen, with no extra model. It suits small-memory cards and code edits.
- Conversation memory is sized automatically from free memory (0.34). The default gpu-memory-utilization is now 1.0. Our scripts still set 0.90, so results stay comparable with 0.26.0.
- 4-bit NVFP4 weight-only checkpoints run as 4-bit weights with float16 math (0.29). Optional MXFP4 unpacking at load (0.31) is untested here.
- New `/health_generate` endpoint (0.35) that checks the server can actually generate.
- Security fixes (0.32): three advisories. Cross-site browser requests are no longer allowed by default.
- For splitting a model across GPUs: dual-batch overlap under tensor parallel (0.35) runs one batch's GPU-to-GPU transfer while another batch computes. This may matter on PCIe. Also expert-parallel improvements for mixture-of-experts models (0.34) and `--async-scheduling-depth` (0.35). None of these is tested on this node yet.
- Fine-tuning related: vLLM does not train models. 0.35 improves LoRA adapter serving (`--max-expert-lora-rank` for mixture-of-experts experts; embedding and output-layer LoRA are now opt-in) and reinforcement-learning loops (weight reload on by default, including LoRA; sleep mode frees and restores GPU memory). Actual training needs a separate environment (peft, trl, bitsandbytes) in float16. QLoRA works on this GPU generation. Qwen3-4B on 1 GPU is the cheap first test. Whether the Qwen3.5-family training kernels run on sm_75 is unverified.

Breaking changes checked: none of our scripts use removed flags. Removed: Mamba1 models, the lm-format-enforcer backend, Python 3.10. The legacy api_server entry point is deprecated (removal in 0.37).

Not changed for this card: no FP4 or FP8 math (needs newer GPUs), no bfloat16, no FlashAttention-2. The rest of the cluster cannot run 0.35.0 until its driver is updated.

## 7. FP4 and 4-bit weights on this card

- Turing has no FP4 hardware. Only Blackwell (sm100, sm120) has it. Hopper does not either.
- vLLM can still store weights in 4 bits and convert them to float16 for each calculation (the Marlin kernel). This saves memory, not math time.
- Minimum GPU generation per format in vLLM 0.35.0:

| Format | Minimum | On this card (7.5) |
|---|---|---|
| NVFP4 (ModelOpt) | 7.5 | Allowed |
| MXFP4 | 8.0 | Refused |
| FP8 (ModelOpt) | 8.9 | Refused |
| Marlin 4-bit integer (AWQ, GPTQ, compressed-tensors) | 7.5 | Allowed |
| ExLlama | 6.0 | Allowed |

- Correction: earlier we said Marlin needs sm80. That was wrong. In 0.35.0 it is 7.5. So the two 4-bit models on disk (Gemma-4-31B-it-qat-w4a16 and Qwen3.6-35B-A3B-AWQ) should load. Gemma does, with a workaround (measured below). Qwen3.6-AWQ is not yet tested on this card.
- Models that cannot run here: Qwen3.5-122B-FP8 (119 GB, and FP8 is refused) and Qwen2.5-72B (136 GB, does not fit).

Prior coding scores (LiveCodeBench, 60-problem set), measured on other GPUs in bf16:

| Model | Score |
|---|---|
| Qwen3.8-27B | 50.0% |
| Gemma-4-31B-it | 66.7% |
| Gemma-4-31B QAT 4-bit | 66.7% |
| Qwen3.6-35B-A3B | 43.3% |
| Qwen3.5-122B | 45.0% |

On this card in float16, only Gemma QAT 4-bit has been re-measured: 70.0% (below).

### Measured: Gemma-4-31B QAT 4-bit on this node (job 65756480, 2026-12-22)

vLLM 0.35.0, 4-bit weights with float16 math, `--gpu-memory-utilization` left out, one run each.

It does not start without a workaround. Some Gemma 4 attention layers use heads 512 wide. For those, the vLLM attention kernel needs 96 KB of on-chip shared memory and this card has 64 KB, so startup fails (job 65756136). `tools/triton-tile-shim` halves that kernel's tile from 32 to 16 tokens, which needs 64 KB. It computes the same attention. Only jobs that put it on `PYTHONPATH` are affected.

| | 4 GPUs | 2 GPUs | 1 GPU |
|---|---|---|---|
| Starts at 16K context | Yes | Yes | No |
| Weights per GPU | 4.96 GiB | 9.57 GiB | 18.69 GiB |
| Conversation memory per GPU | 13.28 GiB | 9.63 GiB | 1.7 GiB (3.9 without CUDA graphs); 5.21 needed |
| Tokens held | 167,221 | 60,617 | - |
| Users at 16K context | 10.2 | 3.7 | - |

On 1 GPU vLLM estimates a maximum context of 1,984 tokens (4,544 without CUDA graphs), too short for coding tools.

Speed with 64 requests at once, against Qwen3.8-27B in float16 on the same node and vLLM version (job 65287541, 4 GPUs):

| Workload (tokens in / out) | Gemma 4-bit, 4 GPUs | Gemma 4-bit, 2 GPUs | Qwen3.8-27B, 4 GPUs | Gemma vs Qwen, 4 GPUs |
|---|---|---|---|---|
| 2048 / 8, output tokens/s | 4.20 | 2.46 | 6.48 | -35% |
| 64 / 1024, output tokens/s | 309.2 | 159.1 | 584.2 | -47% |
| 1024 / 512, output tokens/s | 150.1 | 74.2 | 387.6 | -61% |
| 1024 / 512, mean time to first token | 31.5 s | 269.7 s | 7.0 s | 4.5x longer |

With one request at a time on 4 GPUs, Gemma wrote about 42 tokens/s (median of the server's log during the coding test). The smaller tile is unlikely to explain the gap to Qwen (see the shim check below).

Coding test (same 60 problems and settings, one request at a time, 4 GPUs): **70.0% (42/60)**, against 66.7% (40/60) for the same weights in bfloat16 on an A40 under vLLM 0.26.0. Four problems were gained and two lost, which is within noise at n=60. No sign that float16 hurts this model's coding. 7 answers hit the 8,192-token limit (5 on the A40).

Results: `benchmark/results/0282-gemma4qat-65756480/`. Server logs: `_scratch/cuda-update-test/midway3-0282-v035-65756480/`.

### Is the tile shim the right fix? (checked 2026-12-23)

Yes, until a vLLM release includes the same change.

- vLLM's main branch does the same thing for cards below compute capability 8.0: tile 16 for 512-wide heads ([PR 60317](https://github.com/vllm-project/vllm/pull/60317), merged 2026-12-17). It is not in 0.35.0 or 0.36.0rc1. Others report the same crash on T4 and Quadro RTX 8000 ([issue 38918](https://github.com/vllm-project/vllm/issues/38918)). An SGLang guide uses 16-token tiles for Gemma 4 on T4s ([PR 52725](https://github.com/sgl-project/sglang/pull/52725), open).
- Cause: Triton does not use tensor cores on this card, so it widens float16 values to float32 in shared memory. The need is head width x 4 bytes x (16 + tile): 96 KB at tile 32, 64 KB at tile 16.
- No other vLLM setting or attention backend that avoids it was found.

We timed vLLM's real attention kernel on this card (`tools/triton-tile-shim/bench_tile.py`; 20 repeats per setting on each of two GPUs, which agreed; shapes as with 4 GPUs). Every output matched a float32 reference to about 3e-4 relative error.

| Layer type | Setting | 2,048-token prompt | 8,192-token prompt |
|---|---|---|---|
| Global, heads 512 wide | tile 16, 4 warps (the shim) | 31.5 ms | 502 ms |
| | tile 16, 8 warps | +42% | +37% |
| | tile 16, 4 warps, `num_stages` 1 (as in vLLM main) | same | same |
| Sliding, heads 256 wide | tile 32, 4 warps (vLLM default) | 11.8 ms | 56.3 ms |
| | tile 16, 4 warps | -18% | -19% |
| | tile 32, 8 warps | -16% | -16% |

The shim's setting is the fastest tested for the 512-wide layers. Tile 32 cannot run there, but at width 256 tile 16 is faster than 32, so the smaller tile is unlikely to be a speed cost. Using tile 16 for the 256-wide layers as well could speed up prompt reading by very roughly 5% (estimate, not tested in a server).

## 8. Estimated number of users

All rows are estimates except those marked measured. Method: per GPU 21.11 GiB is usable at 0.90 utilization. Subtract weights and about 3-4.5 GiB of working memory. The rest holds conversation memory. Per-user memory at 16K context comes from measured runs: Qwen3.6-35B-A3B about 0.38 GiB (an A100 run: 11.22 GiB held 14.66 users at 32K); Qwen3.8-27B about 1.29 GiB (this node); Gemma-4-31B about 5.85 GiB (an A40 run: 16.25 GiB held 2.78 users at 16K).

| Model / layout | Weights per GPU | Conversation memory, node | Users at 16K | Users at 32K |
|---|---|---|---|---|
| Qwen3.8-27B fp16, 4 GPUs (measured) | 13.1 GiB | 14.2 GiB | 11 | 5 |
| Qwen3.8-27B 4-bit, 4 GPUs* | ~3.7 GiB | ~52 GiB | ~40 | ~20 |
| Qwen3.8-27B 4-bit, two copies of 2 GPUs* | ~7.4 GiB | ~37 GiB | ~28 | ~14 |
| Qwen3.6-35B-A3B AWQ, 4 GPUs | 5.6 GiB | ~50 GiB | ~130 | ~65 |
| Qwen3.6-35B-A3B AWQ, two copies of 2 GPUs | 11.1 GiB | ~28 GiB | ~72 | ~36 |
| Gemma-4-31B fp16, 4 GPUs | 14.75 GiB | ~13 GiB | ~2 | ~1 |
| Gemma-4-31B QAT 4-bit, 4 GPUs (measured; 32K is half of 16K) | 4.96 GiB | 53.1 GiB | 10 | 5 |

*No 4-bit Qwen3.8-27B is on disk. One would need to be downloaded.

Speed limit: reading prompts runs in float16 math, and 4-bit weights do not speed it up. For 27B-size models with coding tools that send long prompts, prompt reading (about 1,600 tokens/s for the node, measured) likely limits the node to roughly 15-25 active users. That is below the memory numbers above (estimate). 4-bit weights mainly help writing speed. How many connected people this supports depends on how often each is in the middle of a request. That is not measured.

## 9. Agent workload test (job 65310512)

### What it measured

Coding agents (aider, opencode) send the whole conversation again on every turn. Most of each prompt is text the server has already seen. If the server keeps the processed form of that text (the prefix cache), it only has to read the new part. Reading prompts is the slowest step on this node, so this matters more than raw speed.

The test played back synthetic agent sessions against Qwen3.8-27B on 4 GPUs (vLLM 0.35.0, float16, no `--gpu-memory-utilization`, thinking off, temperature 0 so every setup saw the same conversations). Load generator: vLLM's `benchmarks/multi_turn` from the v0.35.0 release, 8 clients. Each session had a 4,000-token instruction block shared by all sessions, 4,000 tokens of its own context, then 350-550 new tokens and a 100-150 token answer per turn. These sizes follow a public trace of tool-using agents (Mooncake `toolagent_trace.jsonl`: median prompt 6,346 tokens, 55% of prompt blocks repeated).

| Phase | Sessions | What it tests |
|---|---|---|
| 1 | 16 | Everything fits in GPU memory (about 0.76x of it) |
| 2 | 44 | About 1.65x what GPU memory holds, so old sessions are pushed out |

| Setup | Server change | Purpose |
|---|---|---|
| A | none (prefix caching on) | Baseline. For this model the cache is reused only in steps of 832 tokens. |
| B | `--prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint` | Reuse cached text in steps of 64 tokens |
| C | `--kv-offloading-size 48` | Keep pushed-out sessions in 48 GiB of CPU memory instead of dropping them |

The plan was checked against the vLLM 0.35.0 source before submission. That review found three problems that were fixed first: a CPU-tier setting that would fail at startup, a load generator that could not import its libraries, and answers that would have come back empty because of the model's thinking mode.

### Results

Phase 1, sessions fit in GPU memory (152 requests in both setups):

| | A | B | Change |
|---|---|---|---|
| Share of prompt tokens served from cache | 87.1% | 89.7% | +2.6 points |
| Prompt tokens re-read per request | 1,354 | 1,081 | -20% |
| Mean time to first token | 4.16 s | 3.67 s | -12% |
| Mean time per output token | 157 ms | 135 ms | -14% |
| Total time | 435.8 s | 378.5 s | -13% |
| Longest wait for first token | 47.0 s | 47.0 s | same (first turns, nothing cached yet) |

Phase 2, more sessions than GPU memory holds (216 requests in both setups):

| | A | B |
|---|---|---|
| Share served from cache | 36.1% | 35.5% |
| Prompt tokens re-read per request | 5,931 | 5,990 |
| Mean time to first token | 9.91 s | 10.09 s |
| Mean time per output token | 425 ms | 432 ms |
| Total time | 1,709 s | 1,726 s |

No running request was pushed out of memory in either setup (0 preemptions).

What this shows:

1. With all sessions in GPU memory, B re-reads 20% fewer prompt tokens and is 12-14% faster. The cost is nothing measurable: same memory (4.72 GiB per GPU), same startup time.
2. Once there are more sessions than GPU memory holds, B makes no difference. Both re-read about 64% of each prompt (5,931 of about 9,300 tokens). This is the waste setup C is meant to remove.
3. B gave identical answers for one long prompt answered fresh and then from cache.

### Setup C did not run

The server failed at startup: `AttributeError: module 'os' has no attribute 'memfd_create'`. vLLM's CPU tier calls this Python function when the tier is split into several pieces (this model has four kinds of cached state). The Python 3.12.9 build all our environments use (`/software/python-miniforge-25.3.0`) was compiled without it, although the node's C library (glibc 2.28) has it. It is not a GPU or driver problem; `/dev/shm` had 95 GB free.

Fix prepared, not yet run: a small `sitecustomize.py` (`_scratch/agent-bench/memfd-shim/`) adds `os.memfd_create` by calling the C library directly. It works on a login node (create, size and map a shared region). `tools/agent-workload-test.sbatch` now puts it on the path for setup C only.

### Notes

- The load generator stopped some conversations early: phase 1 ran 152 of 160 planned requests (8 of 16 conversations finished), phase 2 ran 216 of 264 (12 of 44). The counts were the same in A and B, and prompt totals matched within 0.1%, so the comparison is fair.
- Mean time per output token is higher here (135-432 ms) than in the earlier load tests because every request carries an 8,000-13,000 token prompt and prompt reading shares the GPUs with answer writing.
- Results: `_scratch/agent-bench/run-65310512/` (server and client logs, server statistics every 30 s, per-request client statistics). Script: `tools/agent-workload-test.sbatch`.

## 10. Open items and next steps

Items 3 and 4 are partly done. The others have not been started.

1. Rerun Qwen3-4B under 0.35.0 without `--gpu-memory-utilization` (the 27B rerun, job 65287541, fixed the 27B slowdown this way). Change the default in our scripts for 0.35.0.
2. Fix the `wait` bug (lines 185 and 208 of tools/cuda-update-test-suite.sbatch). Rerun share, coloc and sleep in the 0.35.0 env. Compare one 4-GPU split, two 2-GPU copies and four 1-GPU copies, with and without dual-batch overlap.
3. Load-test Qwen3.6-AWQ at 8, 16, 32 and 64 concurrent users, and Gemma QAT 4-bit at 8, 16 and 32 (64 is done, section 7).
4. Re-run the 60-problem coding test in float16 on this node for Qwen3.8-27B (Gemma QAT 4-bit is done, section 7). Generate on 0282 with tools/stage2_bench.py. Score on caslake with tools/stage2_score.py.
5. Optional: pin transformers 5.14.1 in the cu130 0.26.0 env.
6. Optional: build a separate training env and run a QLoRA test on Qwen3-4B.
7. Rerun setup C of the agent workload test with the `memfd_create` shim: `sbatch --reservation=mehta5_206 --export=ALL,SETUPS=C tools/agent-workload-test.sbatch`. If B helps and C works, also test B and C together, and use `--prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint` by default for this model.

## 11. File and job reference

| What | Where |
|---|---|
| Results (gitignored; only copy) | `/project/rcc/mehta5/vllm/_scratch/cuda-update-test/` |
| Dec 10 run folders | `midway3-0282-cu129-64539361/`, `midway3-0282-cu130-64539533/`, `suite-midway3-0282-64541022/`, `slurm-*.out` |
| New run output (expected) | `midway3-0282-v035-65284788/` and `slurm-65284788.out` |
| Node test script | `tools/cuda-update-test.sbatch` |
| Suite script (has the `wait` bug) | `tools/cuda-update-test-suite.sbatch` |
| Env build script | `tools/build_vllm_0282_env.sh` |
| GPU stack helper | `tools/gpu_stack.sh` |
| cu129 env | `/project/rcc/mehta5/conda-envs/vllm-serve-cu129` |
| cu130 env | `/project/rcc/mehta5/conda-envs/vllm-serve-cu130` |
| 0.35.0 env | `/project/rcc/mehta5/conda-envs/vllm-serve-0282-v0350` |
| Git branch / commit | `worktree-vllm035-0282-env`, 1d245d2 (origin) |

Job IDs: 64539361 (cu129), 64539533 (cu130), 64541022 (suite), 65284788 (0.35.0, completed), 65287541 (0.35.0 27B rerun without the memory setting, completed), 65310512 (agent workload, A and B completed, C failed at startup).

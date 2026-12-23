#!/bin/bash
#SBATCH --job-name=mrefresh-nest-cuda-update-test
#SBATCH --partition=gpu
#SBATCH --account=rcc-staff
#SBATCH --qos=gpu
#SBATCH --nodelist=midway3-0282
#SBATCH --exclude=midway3-[0600-0608],midway3-0315
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --output=/project/rcc/mehta5/vllm/_scratch/cuda-update-test/slurm-%j.out

# cuda-update-test: per-NODE throughput + correctness benchmark (not a billing measurement).
#
# Written for midway3-0282 (4x Quadro RTX 6000, Turing sm_75, 24 GB, fp16-only) after its
# driver was upgraded to the CUDA 13.0 branch (2026-12-04). It reuses bench_billing.py's three
# reference profiles VERBATIM (lengths, prompt counts, concurrency 64, seed 1234), so its
# numbers line up with billing/rate_table.json rows -- but it NEVER writes the rate table.
#
#   sbatch tools/cuda-update-test.sbatch                                   # cu129 env (proven)
#   sbatch --export=ALL,ENV_KIND=cu130 tools/cuda-update-test.sbatch       # separate CUDA-13 venv
#   sbatch --export=ALL,ENV_KIND=v035 tools/cuda-update-test.sbatch        # vLLM 0.35.0 venv (0282 only)
#   sbatch --nodelist=<node> --export=ALL,RUNS="bench-cuda-update-test-qwen3-4b:/path:1" tools/cuda-update-test.sbatch
#
# RUNS is a space-separated list of SERVED_NAME:MODEL_DIR:TP; each is served on the first TP GPUs,
# accept-checked with tools/stage1_smoke.py, then load-tested with `vllm bench serve`.
#
# Gemma 4 QAT 4-bit (Marlin weights, fp16 math), speed at TP 4/2/1 plus the coding set at TP 4:
#   M=/project/rcc/mehta5/vllm/models/Gemma-4-31B-it-qat-w4a16; N=bench-cuda-update-test-gemma4qat
#   sbatch --reservation=mehta5_206 --time=06:00:00 --export=ALL,ENV_KIND=v035,GPU_MEM_UTIL=none,\
#   CODE_TP=4,PY_SHIM_DIR=$PWD/tools/triton-tile-shim,EXTRA_SERVE_ARGS=--language-model-only,RUNS="$N:$M:4 $N:$M:2 $N:$M:1" tools/cuda-update-test.sbatch
# Score the coding output on caslake with tools/stage2_score.py.
#
# FENCES: job name starts 'mrefresh-nest' (invisible to billing_sweep + production discovery);
# every served name starts 'bench-' (never a MODEL_REGISTRY key). Asserted below.

set -uo pipefail

REPO=/project/rcc/mehta5/vllm
ENV_KIND="${ENV_KIND:-cu129}"
DTYPE="${DTYPE:-half}"                 # Turing has no bf16
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}" # stage1 accept-check sends max_tokens=8192 + prompt
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"   # "none" = omit the flag (vLLM >= 0.34 sizes the KV cache itself)
EXTRA_SERVE_ARGS="${EXTRA_SERVE_ARGS:-}"  # appended to every vllm serve, e.g. --language-model-only
CODE_TP="${CODE_TP:-}"                 # if set, also generate the frozen 60-problem coding set on the run with this TP
CODE_BUDGET_S="${CODE_BUDGET_S:-10800}" # wall-clock cap for that generation (serial, concurrency 1)
PY_SHIM_DIR="${PY_SHIM_DIR:-}"         # prepended to PYTHONPATH, e.g. .../tools/triton-tile-shim (Gemma 4 on Turing)
EAGER="${EAGER:-auto}"                 # auto = CUDA graphs, fall back to eager if serve fails
RUNS="${RUNS:-bench-cuda-update-test-qwen3-4b:$REPO/models/Qwen3-4B:1 bench-cuda-update-test-qwen38-27b:$REPO/models/Qwen3.8-27B:4}"
OUT_ROOT="${OUT_ROOT:-$REPO/_scratch/cuda-update-test}"
SEED=1234

case "${SLURM_JOB_NAME:-}" in
  mrefresh-nest*) : ;;
  *) echo "FENCE VIOLATION: job name '${SLURM_JOB_NAME:-}' must start 'mrefresh-nest'"; exit 3 ;;
esac
case "${SLURM_JOB_NODELIST:-}" in
  *midway3-060*) echo "FENCE VIOLATION: H200 node ${SLURM_JOB_NODELIST}"; exit 3 ;;
esac
for run in $RUNS; do
  case "${run%%:*}" in bench-*) : ;; *) echo "FENCE VIOLATION: served name '${run%%:*}' must start bench-"; exit 3 ;; esac
done

# --- environment ------------------------------------------------------------ #
unset TMPDIR SLURM_TMPDIR
export TMPDIR="/tmp/${USER}-vllmjob/${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
module load python/miniforge-25.3.0 gcc/12.2.0
case "$ENV_KIND" in
  cu129)
    ENV=/project/rcc/mehta5/conda-envs/vllm-serve-cu129
    module load cuda/12.8
    eval "$(mamba shell hook --shell bash)"; mamba activate "$ENV"
    export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}" ;;
  cu130)
    ENV=/project/rcc/mehta5/conda-envs/vllm-serve-cu130
    module load cuda/13.2
    source "$ENV/bin/activate" ;;
  v035)  # vLLM 0.35.0 / torch 2.14 (CUDA 13), midway3-0282 only -- tools/build_vllm_0282_env.sh
    ENV=/project/rcc/mehta5/conda-envs/vllm-serve-0282-v0350
    module load cuda/13.2
    source "$ENV/bin/activate" ;;
  *) echo "unknown ENV_KIND=$ENV_KIND"; exit 2 ;;
esac
[ -n "$PY_SHIM_DIR" ] && export PYTHONPATH="$PY_SHIM_DIR${PYTHONPATH:+:$PYTHONPATH}"
: "${CUDA_HOME:=$(dirname "$(dirname "$(command -v nvcc)")")}"
export CUDA_HOME
export VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0
export HF_HOME=/project/rcc/mehta5/hf-cache HF_HUB_OFFLINE=1
export VLLM_CACHE_ROOT=/project/rcc/mehta5/.serve-cache/vllm-$ENV_KIND
# Persistent per-env Triton cache: sm_75 has never been compiled here, so the first run is cold.
export TRITON_CACHE_DIR=/project/rcc/mehta5/.serve-cache/triton-$ENV_KIND
export VLLM_ENGINE_READY_TIMEOUT_S=2400
export XDG_CACHE_HOME="$TMPDIR/xdg" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"
export TORCH_EXTENSIONS_DIR="$TMPDIR/torch_ext" TORCH_HOME="$TMPDIR/torch_home"
export FLASHINFER_WORKSPACE_BASE="$TMPDIR/flashinfer"
mkdir -p "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME" "$TORCHINDUCTOR_CACHE_DIR" \
         "$TORCH_EXTENSIONS_DIR" "$TORCH_HOME" "$FLASHINFER_WORKSPACE_BASE"

OUT="$OUT_ROOT/$(hostname -s)-$ENV_KIND-${SLURM_JOB_ID}"
mkdir -p "$OUT"
{
  echo "date: $(date -Is)"; echo "node: $(hostname)"; echo "env: $ENV ($ENV_KIND)"
  echo "cuda_home: $CUDA_HOME"
  nvidia-smi --query-gpu=index,name,driver_version,memory.total,compute_cap --format=csv
  nvidia-smi | sed -n 3p
  python -c "import torch,vllm;print('torch',torch.__version__,'cuda',torch.version.cuda,'vllm',vllm.__version__);print('arch_list',torch.cuda.get_arch_list());print('cc',torch.cuda.get_device_capability(0))"
  echo "runs: $RUNS"; echo "dtype=$DTYPE max_model_len=$MAX_MODEL_LEN gpu_mem_util=$GPU_MEM_UTIL eager=$EAGER extra=$EXTRA_SERVE_ARGS code_tp=$CODE_TP shim=$PY_SHIM_DIR"
} 2>&1 | tee "$OUT/env.txt"

PROFILES=(
  "prefill_heavy 2048 8 256 64"
  "decode_heavy 64 1024 128 64"
  "balanced 1024 512 256 64"
)

serve_and_bench() {   # served_name model_dir tp eager(0|1)
  local name="$1" mdir="$2" tp="$3" eager="$4" port=$((8600 + RANDOM % 300))
  local tag="${name}_tp${tp}_$([ "$eager" = 1 ] && echo eager || echo graphs)"
  local log="$OUT/serve_${tag}.log"
  local devs; devs=$(seq -s, 0 $((tp - 1)))
  local eflag=(); [ "$eager" = 1 ] && eflag=(--enforce-eager)
  local mflag=(); [ "$GPU_MEM_UTIL" != none ] && mflag=(--gpu-memory-utilization "$GPU_MEM_UTIL")
  local rparser=qwen3; case "$(basename "$mdir")" in [Gg]emma-4*) rparser=gemma4 ;; esac
  echo "=== $(date '+%T') $tag on GPUs $devs (port $port) ==="
  CUDA_VISIBLE_DEVICES="$devs" vllm serve "$mdir" \
    --served-model-name "$name" --host 127.0.0.1 --port "$port" \
    --tensor-parallel-size "$tp" --dtype "$DTYPE" --trust-remote-code \
    --enable-prefix-caching --max-model-len "$MAX_MODEL_LEN" \
    --reasoning-parser "$rparser" \
    "${mflag[@]}" "${eflag[@]}" $EXTRA_SERVE_ARGS > "$log" 2>&1 &
  local spid=$! t0=$SECONDS
  # stage1 accept-check doubles as the readiness wait (it polls /v1/models, fails fast if serve dies)
  export SMOKE_SERVE_PID=$spid SMOKE_DEADLINE_EPOCH=$(( $(date +%s) + 3000 ))
  python "$REPO/tools/stage1_smoke.py" client "http://127.0.0.1:$port" "$name" "$OUT/accept_${tag}.json"
  local rc=$?
  if ! kill -0 "$spid" 2>/dev/null; then
    echo "SERVE DIED for $tag (rc=$rc); tail of log:"; tail -40 "$log"; return 10
  fi
  echo "ready+accept in $((SECONDS - t0))s (accept rc=$rc)"
  grep -iE "attention backend|Using .*backend|dtype|KV cache|Maximum concurrency|graph capturing finished|model loading took" "$log" | head -20
  for p in "${PROFILES[@]}"; do
    set -- $p
    vllm bench serve --backend openai --base-url "http://127.0.0.1:$port" --endpoint /v1/completions \
      --model "$name" --tokenizer "$mdir" --trust-remote-code --dataset-name random \
      --random-input-len "$2" --random-output-len "$3" --num-prompts "$4" --max-concurrency "$5" \
      --seed "$SEED" --ignore-eos --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
      --save-result --result-filename "$OUT/bench_${tag}_$1.json" > "$OUT/bench_${tag}_$1.log" 2>&1 \
      || echo "bench profile $1 FAILED (see $OUT/bench_${tag}_$1.log)"
    grep -E "Successful requests|Benchmark duration|Total input tokens|Output token throughput|Mean TTFT|Median TPOT" "$OUT/bench_${tag}_$1.log" | sed "s/^/  [$1] /"
  done
  if [ "$CODE_TP" = "$tp" ]; then
    echo "=== $(date '+%T') coding set (60 problems, serial) for $tag ==="
    MODEL_DIR="$mdir" TP="$tp" NEST_SERVE_PID=$spid NEST_DEADLINE_EPOCH=$(( $(date +%s) + CODE_BUDGET_S )) \
      python "$REPO/tools/stage2_bench.py" client "http://127.0.0.1:$port" "$name" "$OUT/stage2_gen_${tag}.json" \
      > "$OUT/stage2_gen_${tag}.log" 2>&1 || echo "coding generation rc=$? (see $OUT/stage2_gen_${tag}.log)"
    tail -3 "$OUT/stage2_gen_${tag}.log"
  fi
  kill "$spid" 2>/dev/null; wait "$spid" 2>/dev/null
  sleep 10
  return 0
}

for run in $RUNS; do
  IFS=: read -r name mdir tp <<< "$run"
  case "$EAGER" in
    auto) serve_and_bench "$name" "$mdir" "$tp" 0 || { echo "graphs failed -> retrying eager"; serve_and_bench "$name" "$mdir" "$tp" 1; } ;;
    *)    serve_and_bench "$name" "$mdir" "$tp" "$EAGER" ;;
  esac
done
echo "=== done $(date '+%T'); results in $OUT ==="

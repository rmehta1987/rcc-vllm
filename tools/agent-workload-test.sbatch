#!/bin/bash
#SBATCH --job-name=mrefresh-nest-agent-workload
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
#SBATCH --time=03:15:00
#SBATCH --output=/project/rcc/mehta5/vllm/_scratch/agent-bench/slurm-%j.out
#
# Agent-like multi-turn workload on Qwen3.8-27B (TP=4, fp16), vLLM 0.35.0, midway3-0282 only.
#   sbatch --reservation=mehta5_206 tools/agent-workload-test.sbatch
#   SETUPS="A B C" (default) -- override with --export=ALL,SETUPS="A B"
#
# Setups (plan reviewed against the 0.35.0 source; see CUDA13_VLLM035_MIDWAY3-0282.md):
#   A  baseline (prefix caching on; hits only on 832-token block boundaries for this hybrid model)
#   B  A + --prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint (finer prefix reuse)
#   C  A + --kv-offloading-size 48 (CPU RAM tier for evicted KV, OffloadingConnector)
# Phases per setup (vLLM benchmarks/multi_turn v0.35.0, separate text per phase):
#   1 "fits"     16 sessions x 20 messages, ~160K tokens held at the end (0.76x GPU KV)
#   2 "overflow" 44 sessions x 12 messages, ~345K tokens (1.65x GPU KV)
# Common: thinking off and temperature 0 so A/B/C see identical conversations; no
# --gpu-memory-utilization (vLLM >= 0.34 sizes the KV cache itself; job 65287541).
set -u
REPO=/project/rcc/mehta5/vllm
BENCH=$REPO/_scratch/agent-bench
W=$BENCH/vllm-multi-turn-v0.35.0
MODEL=$REPO/models/Qwen3.8-27B
SERVED=bench-agent-qwen38-27b
SETUPS="${SETUPS:-A B C}"
OFFLOAD_GIB="${OFFLOAD_GIB:-48}"
CLIENT_PY=/project/rcc/mehta5/conda-envs/agent-bench-client/bin/python
OUT="$BENCH/run-${SLURM_JOB_ID:-manual}"; mkdir -p "$OUT"

module load python/miniforge-25.3.0 gcc/12.2.0 cuda/13.2
ENV=/project/rcc/mehta5/conda-envs/vllm-serve-0282-v0350
source "$ENV/bin/activate"
export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_CACHE_ROOT=/project/rcc/mehta5/.serve-cache/vllm-v035
export TRITON_CACHE_DIR=/project/rcc/mehta5/.serve-cache/triton-v035

{ echo "date: $(date -Is)"; echo "node: $(hostname)"; uname -r
  nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
  python -c 'import vllm,torch;print("vllm",vllm.__version__,"torch",torch.__version__)'
  df -h /dev/shm; free -g; echo "setups: $SETUPS offload_gib=$OFFLOAD_GIB"; } > "$OUT/env.txt" 2>&1
cat "$OUT/env.txt"

# CPU tier lives in /dev/shm; shrink it if the node cannot hold the requested size.
SHM_FREE_GIB=$(df -BG --output=avail /dev/shm | tail -1 | tr -dc 0-9)
if [ "${SHM_FREE_GIB:-0}" -lt $((OFFLOAD_GIB + 8)) ]; then
  OFFLOAD_GIB=$(( SHM_FREE_GIB > 24 ? SHM_FREE_GIB - 8 : 16 ))
  echo "WARNING: /dev/shm has ${SHM_FREE_GIB} GiB free; CPU tier reduced to ${OFFLOAD_GIB} GiB" | tee -a "$OUT/env.txt"
fi

COMMON=(--served-model-name "$SERVED" --host 127.0.0.1 --tensor-parallel-size 4 --dtype half
        --trust-remote-code --enable-prefix-caching --max-model-len 16384 --reasoning-parser qwen3
        --default-chat-template-kwargs '{"enable_thinking": false}'
        --override-generation-config '{"temperature": 0}')
extra_args() {
  case "$1" in
    A) ;;
    B) echo "--prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint" ;;
    C) echo "--kv-offloading-size $OFFLOAD_GIB" ;;
  esac
}

SPID=""; MPID=""
cleanup() {
  [ -n "$MPID" ] && kill "$MPID" 2>/dev/null; MPID=""
  [ -n "$SPID" ] && kill "$SPID" 2>/dev/null; sleep 5
  [ -n "$SPID" ] && kill -9 "$SPID" 2>/dev/null; SPID=""
  pkill -u "$USER" -f 'VLLM::|vllm serve|multiprocessing.spawn' 2>/dev/null; sleep 5
  pkill -9 -u "$USER" -f 'VLLM::|vllm serve|multiprocessing.spawn' 2>/dev/null; sleep 3
}
trap cleanup EXIT

scrape() {  # file label
  { echo "### $(date +%s) $2"; curl -s --max-time 10 "http://127.0.0.1:$PORT/metrics" | grep -E '^vllm:'; } >> "$1"
}

run_phase() {  # setup phase cfg sessions cap_min
  local s=$1 ph=$2 cfg=$3 k=$4 cap=$5
  echo "--- $(date '+%T') setup $s phase $ph ($cfg, $k sessions, cap ${cap}m)"
  scrape "$OUT/metrics_${s}.txt" "phase${ph}_start"
  ( cd "$W" && PYTHONPATH="$BENCH/shim" timeout "${cap}m" "$CLIENT_PY" benchmark_serving_multi_turn.py \
      -i "$cfg" -m "$MODEL" --served-model-name "$SERVED" -u "http://127.0.0.1:$PORT" \
      -p 8 -k "$k" --conversation-sampling round_robin --request-timeout-sec 1800 \
      --no-early-stop --seed 1234 --trust-remote-code \
      --stats-json-output "$OUT/stats_${s}_phase${ph}.json" ) > "$OUT/client_${s}_phase${ph}.log" 2>&1
  local rc=$?
  scrape "$OUT/metrics_${s}.txt" "phase${ph}_end"
  echo "    client rc=$rc (124 = hit the ${cap}m cap)"
  grep -iE 'ttft|tpot|requests_per_sec|runtime|invalid' "$OUT/client_${s}_phase${ph}.log" | tail -12 | sed 's/^/    /'
}

for s in $SETUPS; do
  PORT=$((8700 + RANDOM % 200))
  read -r -a EXTRA <<< "$(extra_args "$s")"
  echo; echo "=========== $(date '+%T') setup $s: ${EXTRA[*]:-(baseline)} port $PORT"
  # C: miniforge Python 3.12.9 lacks os.memfd_create, which the CPU KV tier needs (job 65310512
  # failed with AttributeError). The shim adds it from glibc 2.28 via ctypes.
  SHIM=""; [ "$s" = C ] && SHIM="$BENCH/memfd-shim"
  PYTHONPATH="${SHIM}${SHIM:+:}${PYTHONPATH:-}" CUDA_VISIBLE_DEVICES=0,1,2,3 \
    vllm serve "$MODEL" "${COMMON[@]}" --port "$PORT" "${EXTRA[@]}" > "$OUT/serve_${s}.log" 2>&1 &
  SPID=$!
  ok=0
  for i in $(seq 1 180); do   # up to 30 min to load
    kill -0 "$SPID" 2>/dev/null || break
    curl -sf --max-time 5 "http://127.0.0.1:$PORT/v1/models" >/dev/null && { ok=1; break; }
    sleep 10
  done
  if [ $ok != 1 ]; then
    echo "SERVE FAILED for setup $s; tail:"; tail -30 "$OUT/serve_${s}.log" | sed 's/^/    /'
    cleanup; continue
  fi
  echo "    ready after ~$((i * 10)) s"
  grep -hoE 'Creating v1 connector with name: [A-Za-z]+|Creating offloading spec with name: [A-Za-z]+|Extended KV cache to [0-9]+ blocks \([0-9.]+ GiB\)|GPU KV cache size: [0-9,]+ tokens|Setting attention block size to [0-9]+ tokens' "$OUT/serve_${s}.log" | sort -u | sed 's/^/    /'
  ( while true; do scrape "$OUT/metrics_${s}.txt" periodic; sleep 30; done ) & MPID=$!

  # Warm-up: absorb Triton JIT on long prompts (text unrelated to both phases).
  for n in 1 2; do head -c 34000 "$REPO/CHANGELOG.md" | tail -c $((30000 + n * 1000)) > "$OUT/warm.txt"
    curl -s --max-time 900 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
      -d "$(python -c 'import json,sys;print(json.dumps({"model":sys.argv[1],"max_tokens":16,"messages":[{"role":"user","content":open(sys.argv[2]).read()}]}))' "$SERVED" "$OUT/warm.txt")" > /dev/null
  done
  echo "    warm-up done $(date '+%T')"

  run_phase "$s" 1 phase1_fits.json 16 10
  run_phase "$s" 2 phase2_overflow.json 44 38

  # Correctness: one fixed ~8K-token prompt answered cold then cached; first answers should agree.
  if [ "$s" != A ]; then
    head -c 32000 "$W/pg1184.txt" | tail -c 30000 > "$OUT/check.txt"; echo "Summarize the passage above in three sentences." >> "$OUT/check.txt"
    for t in cold cached; do
      curl -s --max-time 900 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
        -d "$(python -c 'import json,sys;print(json.dumps({"model":sys.argv[1],"max_tokens":64,"temperature":0,"messages":[{"role":"user","content":open(sys.argv[2]).read()}]}))' "$SERVED" "$OUT/check.txt")" \
        | python -c 'import json,sys;print(json.load(sys.stdin)["choices"][0]["message"]["content"])' > "$OUT/check_${s}_${t}.txt" 2>&1
    done
    if cmp -s "$OUT/check_${s}_cold.txt" "$OUT/check_${s}_cached.txt"; then echo "    correctness: cold == cached (identical)"
    else echo "    correctness: cold != cached; first words:"; head -c 200 "$OUT/check_${s}_cold.txt" | sed 's/^/      cold:   /'; echo; head -c 200 "$OUT/check_${s}_cached.txt" | sed 's/^/      cached: /'; echo; fi
  fi
  scrape "$OUT/metrics_${s}.txt" final
  grep -cE 'Preempt' "$OUT/serve_${s}.log" | sed 's/^/    log lines mentioning preemption: /'
  cleanup
done
echo "=== done $(date '+%T'); results in $OUT ==="

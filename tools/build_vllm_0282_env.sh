#!/bin/bash
# build_vllm_0282_env.sh -- build a node-specific vLLM env for midway3-0282 ONLY.
#
#   bash tools/build_vllm_0282_env.sh [VLLM_VERSION]      # default 0.35.0; run on a LOGIN node
#
# Why a separate env: vLLM >= 0.27 wheels pin a CUDA-13 torch (0.35.0: torch==2.14.0,
# nvidia-cutlass-dsl[cu13]). Every other node runs driver 535 (CUDA 12.2) and cannot load
# them ("driver too old"). midway3-0282 got an R580 driver (580.178.04, CUDA 13.0) on
# 2026-12-04, so it is the only node where the current release can run. The cu129/cu130
# 0.26.0 envs are left untouched; production does not use this env.
#
# Turing check (done 2026-12-16 with cuobjdump on the 0.35.0 x86_64 wheel): sm_75 SASS is
# present in _C_stable_libtorch (63 kernels) and _moe_C_stable_libtorch (24); FlashAttention-2
# is sm_80-only, so attention runs on the Triton backend, as it already did under 0.26.0.
#
# Install needs internet (login node only; compute nodes are offline). CPU-only, no GPU job.
set -euo pipefail
VER="${1:-0.35.0}"
PY=/software/python-miniforge-25.3.0-el8-x86_64/bin/python3.12
ENV=/project/rcc/mehta5/conda-envs/vllm-serve-0282-v${VER//./}

if [ -e "$ENV" ]; then echo "refusing: $ENV exists" >&2; exit 1; fi
"$PY" -m venv "$ENV"
# Keep pip's cache off $HOME (quota; see commit 0ced4b0).
export PIP_CACHE_DIR=/project/rcc/mehta5/.pip-cache
"$ENV/bin/pip" install --quiet --upgrade pip
"$ENV/bin/pip" install "vllm==${VER}"

"$ENV/bin/python" -I - <<'EOF'
import importlib.metadata as m, torch
print("vllm", m.version("vllm"), "torch", torch.__version__, "torch.cuda", torch.version.cuda,
      "transformers", m.version("transformers"))
print("torch arch_list", torch.cuda.get_arch_list() if hasattr(torch.cuda, "get_arch_list") else "?")
EOF
echo "built $ENV"

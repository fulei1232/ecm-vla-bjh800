#!/usr/bin/env bash
set -eu
M2_ROOT=/media/fulei/fuleivla/ecm_vla/runs/robomme_physttt_m2_20261129
M2_NAME=${1:-tests}
M2_WORK="$M2_ROOT/runs/$M2_NAME"
M2_POLICY=/media/fulei/fuleivla/acm_vla/vendor/robomme_policy_learning
M2_PYTHON=/media/fulei/fuleivla/adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning/.venv/bin/python
case "$M2_NAME" in tests|m2_ours|m2_nogate|prepare) ;; *) exit 2;; esac
mkdir -p "$M2_WORK"/{tmp,cache,jax_cache,cuda_cache}
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$M2_ROOT/source:$M2_POLICY/src:$M2_POLICY/packages/openpi-client/src"
export TMPDIR="$M2_WORK/tmp" TMP="$M2_WORK/tmp" TEMP="$M2_WORK/tmp"
export XDG_CACHE_HOME="$M2_WORK/cache" CUDA_CACHE_PATH="$M2_WORK/cuda_cache"
export JAX_COMPILATION_CACHE_DIR="$M2_WORK/jax_cache"
export OPENPI_DATA_HOME="$M2_ROOT/assets/openpi"
export HF_HOME="$M2_WORK/cache/hf" HF_DATASETS_CACHE="$M2_WORK/cache/hf/datasets"
export TORCH_HOME="$M2_WORK/cache/torch" MPLCONFIGDIR="$M2_WORK/cache/matplotlib"
export TRITON_CACHE_DIR="$M2_WORK/cache/triton" NUMBA_CACHE_DIR="$M2_WORK/cache/numba"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false" NCCL_DEBUG=WARN
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0,1,2 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=.90
cd "$M2_ROOT"

#!/usr/bin/env bash
# Source only: all derived data, including third-party caches, stays under eval.
M2_ROOT=/media/fulei/fuleivla/ecm_vla/runs/robomme_physttt_m2_20261129
M2_EVAL="$M2_ROOT/eval"
M2_POLICY=/media/fulei/fuleivla/acm_vla/vendor/robomme_policy_learning
M2_SIM="$M2_POLICY/third_party/robomme_benchmark"
M2_POLICY_PY=/media/fulei/fuleivla/adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning/.venv/bin/python
M2_SIM_PY=/media/fulei/fuleivla/robomme_benchmark/.venv/bin/python
M2_RUNTIME="$M2_EVAL/runtime/$(hostname)"
mkdir -p "$M2_EVAL"/{logs,results,tests} "$M2_RUNTIME"/{tmp,cache,jax,cuda} "$M2_EVAL/assets/openpi/big_vision"
if [[ ! -s "$M2_EVAL/assets/openpi/big_vision/paligemma_tokenizer.model" ]]; then
    cp -n "$M2_ROOT/assets/openpi/big_vision/paligemma_tokenizer.model" "$M2_EVAL/assets/openpi/big_vision/"
fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$M2_EVAL:$M2_ROOT/source:$M2_POLICY/src:$M2_POLICY/packages/openpi-client/src"
export TMPDIR="$M2_RUNTIME/tmp" TMP="$M2_RUNTIME/tmp" TEMP="$M2_RUNTIME/tmp"
export XDG_CACHE_HOME="$M2_RUNTIME/cache" CUDA_CACHE_PATH="$M2_RUNTIME/cuda"
export JAX_COMPILATION_CACHE_DIR="$M2_RUNTIME/jax" OPENPI_DATA_HOME="$M2_EVAL/assets/openpi"
export HF_HOME="$M2_RUNTIME/cache/hf" HF_DATASETS_CACHE="$M2_RUNTIME/cache/hf/datasets"
export TORCH_HOME="$M2_RUNTIME/cache/torch" MPLCONFIGDIR="$M2_RUNTIME/cache/matplotlib"
export TRITON_CACHE_DIR="$M2_RUNTIME/cache/triton" NUMBA_CACHE_DIR="$M2_RUNTIME/cache/numba"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false" XLA_PYTHON_CLIENT_PREALLOCATE=false
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
cd "$M2_EVAL"

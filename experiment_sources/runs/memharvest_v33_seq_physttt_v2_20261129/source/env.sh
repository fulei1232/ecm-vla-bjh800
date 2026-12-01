#!/usr/bin/env bash
scope=/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_seq_physttt_v2_20261129
policy=/media/fulei/fuleivla/adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$scope/source:$policy/src:$policy/packages/openpi-client/src"
export TMPDIR="$scope/tmp" XDG_CACHE_HOME="$scope/cache" CUDA_CACHE_PATH="$scope/cuda_cache"
export OPENPI_DATA_HOME="$scope/cache/openpi" HF_HOME="$scope/cache/hf" TORCH_HOME="$scope/cache/torch"
export MPLCONFIGDIR="$scope/cache/matplotlib" JAX_COMPILATION_CACHE_DIR="$scope/jax_cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0,1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=.88
export JAX_TRACEBACK_FILTERING=off
export TMP="$scope/tmp" TEMP="$scope/tmp" TRITON_CACHE_DIR="$scope/cache/triton"
export HF_DATASETS_CACHE="$scope/cache/hf/datasets" NUMBA_CACHE_DIR="$scope/cache/numba"
cd "$scope"

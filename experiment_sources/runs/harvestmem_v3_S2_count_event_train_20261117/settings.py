from pathlib import Path
ROOT=Path('/media/fulei/fuleivla/ecm_vla')
R=ROOT/'runs/harvestmem_v3_S2_count_event_train_20261117'
BASE=ROOT/'runs/harvestmem_v3_S2_count_isolated_20261117'
OLD=ROOT/'runs/harvestmem_v3_S2_count_semantic_20261116'
DIAG=ROOT/'runs/harvestmem_v3_S2_count_failure_diagnosis_20261117'
FROZEN=ROOT/'runs/harvestmem_v3_S2_count_absolute_20261116/ckpt/mme_vla_suite/k0_count_absolute/399'
POLICY=ROOT.parent/'acm_vla/vendor/robomme_policy_learning'
PY=str(ROOT.parent/'adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning/.venv/bin/python')
SIM=str(ROOT.parent/'robomme_benchmark/.venv/bin/python')
OCC=['/root/SpatialMemoryVLA/.venv/bin/python','-u','/workspace/gpu_occupy.py']
EXPERTS={}
REPLAYS={'train_hold7':('control','density',7,'train'),'train_hold37':('control','density',37,'train'),
 'val_hold207':('frozen','density',207,'validation'),'test_hold1007':('control','density',1007,'test')}
EPISODES=list(REPLAYS)
def environment():
 import os
 env={**os.environ,'OPENPI_DATA_HOME':str(ROOT.parent/'acm_vla/cache/openpi'),'WANDB_MODE':'disabled',
 'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','XLA_PYTHON_CLIENT_PREALLOCATE':'false',
 'VK_ICD_FILENAMES':'/etc/vulkan/icd.d/nvidia_icd.json','PYTHONPATH':f'{R}:{BASE}:{OLD}:{DIAG}:{POLICY}/src:{POLICY}/examples/robomme:{POLICY}/packages/openpi-client/src:{ROOT}:{ROOT}/src:{ROOT}/scripts:{ROOT}/scripts/harvestmem_v3'}
 env.pop('XLA_PYTHON_CLIENT_MEM_FRACTION',None)
 return env

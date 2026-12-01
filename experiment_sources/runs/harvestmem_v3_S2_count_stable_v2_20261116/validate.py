"""Predetermined policy seeds; original single layout and unmodified ending rules."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

ROOT=Path('/media/fulei/fuleivla/ecm_vla')
RUN=ROOT/'runs/harvestmem_v3_S2_count_stable_v2_20261116'
POLICY=ROOT.parent/'acm_vla/vendor/robomme_policy_learning'
PY=str(ROOT.parent/'adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning/.venv/bin/python')
SIM=str(ROOT.parent/'robomme_benchmark/.venv/bin/python')

def lane(stage,checkpoint,seeds,gpu,chunk=16):
    lane_dir=RUN/stage/f'lane{gpu}';lane_dir.mkdir(parents=True,exist_ok=False)
    context=lane_dir/'context.json';port=34000+gpu
    env={**os.environ,'COUNT_ACTION_CHUNK':str(chunk),'CUDA_VISIBLE_DEVICES':str(gpu),'XLA_PYTHON_CLIENT_PREALLOCATE':'false',
         'OPENPI_DATA_HOME':str(ROOT.parent/'acm_vla/cache/openpi'),'PYTHONDONTWRITEBYTECODE':'1',
         'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','VK_ICD_FILENAMES':'/etc/vulkan/icd.d/nvidia_icd.json',
         'PYTHONPATH':f'{POLICY}/src:{POLICY}/examples/robomme:{POLICY}/packages/openpi-client/src:{ROOT}:{ROOT}/src:{ROOT}/scripts:{ROOT}/scripts/harvestmem_v3'}
    env.pop('XLA_PYTHON_CLIENT_MEM_FRACTION',None)
    log=(lane_dir/'server.log').open('w')
    server=subprocess.Popen([PY,'-u',str(RUN/'serve_seeded.py'),'--checkpoint',str(checkpoint),
        '--port',str(port),'--context',str(context),'--seed',str(seeds[0])],cwd=POLICY,env=env,stdout=log,stderr=subprocess.STDOUT)
    rows=[]
    try:
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}));deadline=time.monotonic()+600
        while True:
            if server.poll() is not None:raise RuntimeError(f'{stage}/lane{gpu}: server exited')
            try:
                with opener.open(f'http://127.0.0.1:{port}/healthz',timeout=2) as response:
                    if response.read()==b'OK\n':break
            except OSError:pass
            if time.monotonic()>deadline:raise TimeoutError('server startup')
            time.sleep(2)
        for seed in seeds:
            context.with_suffix('.seed.json').write_text(json.dumps({'seed':seed}))
            out=RUN/stage/f'seed{seed}';out.mkdir()
            with (out/'client.log').open('w') as f:
                subprocess.run([SIM,'-u',str(RUN/'observe_configured.py'),'--port',str(port),'--task','count',
                    '--episode','0','--split','train','--seed','4100000','--arm','k0','--checkpoint',str(checkpoint),
                    '--context',str(context),'--out',str(out)],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=1200,check=True)
            result=json.loads((out/'result.json').read_text())
            assert not result['error'],result['error']
            assert result['N']==2 and result['seed']==4100000 and result['budget']==2800
            assert result['planner_calls']==0 and not result['enforce_stop'] and result['debug_stop_at_step'] is None
            assert result['self_checks']['count_shield']=='fixed_v2' and result['self_checks']['count_false_bottom']=='fixed_v2_r12'
            trace=[json.loads(l) for l in (out/'trace.jsonl').read_text().splitlines()]
            after=[r for r in trace if r['n_in_basket']==2]
            row={'action_chunk':chunk,'stage':stage,'policy_seed':seed,'checkpoint':str(checkpoint),
                 **{k:result[k] for k in ('outcome','reason','steps','n_in_basket','wall_s')},
                 'max_finish_streak':max(r['finish_streak'] for r in trace),
                 'rest_error_at_second_basket':after[0]['rest_error_rad'] if after else None}
            rows.append(row);(out/'summary.json').write_text(json.dumps(row,indent=2));print(json.dumps(row),flush=True)
        if stage=='after' and gpu==0:
            with (lane_dir/'phase_probe.log').open('w') as f:
                subprocess.run([PY,'-u',str(RUN/'phase_probe.py'),'--port',str(port),
                    '--context',str(context),'--out',str(RUN/'phase_probe.json')],
                    cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=600,check=True)
    finally:
        if server.poll() is None:
            server.terminate()
            try:server.wait(timeout=15)
            except subprocess.TimeoutExpired:server.kill();server.wait()
        log.close()
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('verify','after'),required=True);a=p.parse_args()
    for path,digest in json.loads((RUN/'source_hashes.json').read_text()).items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
    seeds=json.loads((RUN/"predeclared.json").read_text())[a.stage+"_policy_seeds"]
    if a.stage=="after":
        previous=json.loads((RUN/"verify_summary.json").read_text())
        assert previous["trials"]==20 and previous["successes"]==20
    ckpt=ROOT/'runs/harvestmem_v3_S2_count_absolute_20261116/ckpt/mme_vla_suite/k0_count_absolute/399'
    assert json.loads((ckpt.parent/'model_input_config.json').read_text())=={'discrete_state_input':True,'max_token_len':128}
    assert json.loads((ckpt.parent/'action_representation.json').read_text())=={'mode':'absolute_joint'}
    assert json.loads((ckpt.parent/'action_sampling.json').read_text())=={'noise':'per_episode'}
    assert json.loads((ckpt.parent/'execution_config.json').read_text())=={'chunk':4,'joint_alpha':.5}
    sampling=json.loads((ckpt.parent/'memory_sampling.json').read_text())
    assert sampling['frames']==32 and sampling['temporal_index']=='absolute'
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(lane,a.stage,ckpt,seeds[g::4],g,4) for g in range(4)]
        rows=[r for f in futures for r in f.result()]
    summary={'rows':rows,'successes':sum(r['outcome']=='success' for r in rows),'trials':len(rows),
             'scene_and_termination_unchanged':True,'policy_seeds_predeclared':seeds}
    (RUN/f'{a.stage}_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)

if __name__=='__main__':main()

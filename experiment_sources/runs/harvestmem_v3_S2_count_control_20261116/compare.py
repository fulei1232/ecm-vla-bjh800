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
RUN=ROOT/'runs/harvestmem_v3_S2_count_control_20261116'
POLICY=ROOT.parent/'acm_vla/vendor/robomme_policy_learning'
PY=str(ROOT.parent/'adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning/.venv/bin/python')
SIM=str(ROOT.parent/'robomme_benchmark/.venv/bin/python')

def lane(stage,checkpoint,seeds,gpu,chunk=16,numerics=None,alpha=1):
    lane_dir=RUN/stage/f'lane{gpu}';lane_dir.mkdir(parents=True,exist_ok=False)
    context=lane_dir/'context.json';port=33000+gpu
    env={**os.environ,'COUNT_NUMERICS':'fixed_noise','COUNT_FILTER_ALPHA':str(alpha),'COUNT_ACTION_CHUNK':str(chunk),'CUDA_VISIBLE_DEVICES':str(gpu),'XLA_PYTHON_CLIENT_PREALLOCATE':'false',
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
            env['COUNT_FILTER_LOG']=str(out/'filter_trace.jsonl')
            with (out/'client.log').open('w') as f:
                subprocess.run([SIM,'-u',str(RUN/'observe_control.py'),'--port',str(port),'--task','count',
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
    finally:
        if server.poll() is None:
            server.terminate()
            try:server.wait(timeout=15)
            except subprocess.TimeoutExpired:server.kill();server.wait()
        log.close()
    return rows

def main():
    for path,digest in json.loads((RUN/'source_hashes.json').read_text()).items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
    settings=json.loads((RUN/'predeclared.json').read_text())
    checkpoint=Path(settings['checkpoint']);seeds=settings['policy_seeds']
    jobs=[('fixed_chunk4',seeds[0::2],0,4,1),('fixed_chunk4',seeds[1::2],1,4,1),
          ('fixed_chunk8_smooth025',seeds[0::2],2,8,.25),('fixed_chunk8_smooth025',seeds[1::2],3,8,.25)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(lane,stage,checkpoint,seeds,gpu,chunk,'fixed_noise',alpha) for stage,seeds,gpu,chunk,alpha in jobs]
        rows=[r for f in futures for r in f.result()]
    result={stage:{'trials':sum(r['stage']==stage for r in rows),'successes':sum(r['stage']==stage and r['outcome']=='success' for r in rows),'rows':[r for r in rows if r['stage']==stage]} for stage in ('fixed_chunk4','fixed_chunk8_smooth025')}
    (RUN/'comparison_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()

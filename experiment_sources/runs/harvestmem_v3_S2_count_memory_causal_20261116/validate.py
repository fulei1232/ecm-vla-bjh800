"""Four paired history conditions; native scene and stopping rules are unchanged."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,os,subprocess,time,urllib.request
from pathlib import Path
ROOT=Path('/media/fulei/fuleivla/ecm_vla')
RUN=ROOT/'runs/harvestmem_v3_S2_count_memory_causal_20261116'
OLD=ROOT/'runs/harvestmem_v3_S2_count_stable_v2_20261116'
POLICY=ROOT.parent/'acm_vla/vendor/robomme_policy_learning'
PY=str(ROOT.parent/'adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning/.venv/bin/python')
SIM=str(ROOT.parent/'robomme_benchmark/.venv/bin/python')
SPEC=json.loads((RUN/'predeclared.json').read_text())
CKPT=Path(SPEC['checkpoint'])

def protected():
    sources=json.loads((RUN/'source_hashes.json').read_text())
    for path,digest in sources.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
    return len(sources)

def lane(mode,gpu):
    lane_dir=RUN/mode;lane_dir.mkdir(exist_ok=False)
    context=lane_dir/'context.json';control=lane_dir/'control.json';port=35200+gpu
    env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'XLA_PYTHON_CLIENT_PREALLOCATE':'false',
         'OPENPI_DATA_HOME':str(ROOT.parent/'acm_vla/cache/openpi'),'PYTHONDONTWRITEBYTECODE':'1',
         'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','VK_ICD_FILENAMES':'/etc/vulkan/icd.d/nvidia_icd.json',
         'PYTHONPATH':f'{POLICY}/src:{POLICY}/examples/robomme:{POLICY}/packages/openpi-client/src:{ROOT}:{ROOT}/src:{ROOT}/scripts:{ROOT}/scripts/harvestmem_v3'}
    env.pop('XLA_PYTHON_CLIENT_MEM_FRACTION',None)
    log=(lane_dir/'server.log').open('w')
    server=subprocess.Popen([PY,'-u',str(RUN/'serve_seeded.py'),'--checkpoint',str(CKPT),'--port',str(port),
        '--context',str(context),'--seed','7','--intervention',mode,'--control',str(control),
        '--audit',str(lane_dir/'memory_audit.jsonl')],cwd=POLICY,env=env,stdout=log,stderr=subprocess.STDOUT)
    rows=[]
    try:
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}));deadline=time.monotonic()+600
        while True:
            if server.poll() is not None:raise RuntimeError(f'{mode}: server exited')
            try:
                with opener.open(f'http://127.0.0.1:{port}/healthz',timeout=2) as response:
                    if response.read()==b'OK\n':break
            except OSError:pass
            if time.monotonic()>deadline:raise TimeoutError('server startup')
            time.sleep(2)
        for seed in SPEC['policy_seeds']:
            context.with_suffix('.seed.json').write_text(json.dumps({'seed':seed}))
            out=lane_dir/f'seed{seed}';out.mkdir()
            with (out/'client.log').open('w') as f:
                subprocess.run([SIM,'-u',str(RUN/'observe_configured.py'),'--port',str(port),'--task','count',
                    '--episode','0','--split','train','--seed','4100000','--arm','k0','--checkpoint',str(CKPT),
                    '--context',str(context),'--out',str(out)],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=1200,check=True)
            result=json.loads((out/'result.json').read_text())
            assert not result['error'],result['error']
            assert result['N']==2 and result['seed']==4100000 and result['budget']==2800
            assert result['planner_calls']==0 and not result['enforce_stop'] and result['debug_stop_at_step'] is None
            assert result['self_checks']['count_shield']=='fixed_v2' and result['self_checks']['count_false_bottom']=='fixed_v2_r12'
            trace=[json.loads(l) for l in (out/'trace.jsonl').read_text().splitlines()]
            first=lambda c:next((r['timestep'] for r in trace if r['n_in_basket']==c),None)
            row={'mode':mode,'seed':seed,**{k:result[k] for k in ('outcome','reason','steps','n_in_basket','wall_s')},
                 'max_finish_streak':max(r['finish_streak'] for r in trace),
                 'first_basket_step':first(1),'second_basket_step':first(2)}
            rows.append(row);(out/'summary.json').write_text(json.dumps(row,indent=2));print(json.dumps(row),flush=True)
            (lane_dir/'summary.json').write_text(json.dumps(rows,indent=2))
        if mode=='full':
            with (lane_dir/'matched_probe.log').open('w') as f:
                subprocess.run([PY,'-u',str(RUN/'matched_probe.py'),'--port',str(port),'--context',str(context),
                    '--control',str(control),'--out',str(RUN/'matched_probe.json')],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=1200,check=True)
    finally:
        if server.poll() is None:
            server.terminate()
            try:server.wait(timeout=15)
            except subprocess.TimeoutExpired:server.kill();server.wait()
        log.close()
    return rows

def main():
    count=protected()
    for name,expected in [('model_input_config.json',{'discrete_state_input':True,'max_token_len':128}),
                          ('action_representation.json',{'mode':'absolute_joint'}),
                          ('action_sampling.json',{'noise':'per_episode'}),
                          ('execution_config.json',{'chunk':4,'joint_alpha':.5})]:
        assert json.loads((CKPT.parent/name).read_text())==expected
    for name in ('observe_configured.py','observe_eval.py','command_smoother.py'):
        assert (RUN/name).read_bytes()==(OLD/name).read_bytes(),name
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(lane,mode,gpu) for gpu,mode in enumerate(SPEC['conditions'])]
        rows=[r for f in futures for r in f.result()]
    assert protected()==count
    (RUN/'summary.json').write_text(json.dumps({'rows':rows,'protected_files_passed':count,'spec':SPEC},indent=2))
    print('All paired trials and matched-input probes completed',flush=True)
if __name__=='__main__':main()

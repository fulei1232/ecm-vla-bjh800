"""Same original Count scene and rules; three policy seeds on three A100s plus baseline."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import urllib.request

ROOT=Path('/media/fulei/fuleivla/ecm_vla')
RUN=ROOT/'runs/harvestmem_v3_S2_count_actual_history_20261116'
POLICY=ROOT.parent/'acm_vla/vendor/robomme_policy_learning'
PY=str(ROOT.parent/'adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning/.venv/bin/python')
SIM=str(ROOT.parent/'robomme_benchmark/.venv/bin/python')


def evaluate(label, ckpt, seed, gpu):
    out=RUN/'evaluation'/label
    out.mkdir(parents=True,exist_ok=False)
    context=out/'context.json'
    port=29860+gpu
    with socket.socket() as sock:sock.bind(('127.0.0.1',port))
    env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'XLA_PYTHON_CLIENT_PREALLOCATE':'false',
         'OPENPI_DATA_HOME':str(ROOT.parent/'acm_vla/cache/openpi'),'PYTHONDONTWRITEBYTECODE':'1',
         'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','VK_ICD_FILENAMES':'/etc/vulkan/icd.d/nvidia_icd.json',
         'PYTHONPATH':f'{POLICY}/src:{POLICY}/examples/robomme:{POLICY}/packages/openpi-client/src:{ROOT}:{ROOT}/src:{ROOT}/scripts:{ROOT}/scripts/harvestmem_v3'}
    env.pop('XLA_PYTHON_CLIENT_MEM_FRACTION',None)
    assert (ckpt.parent/'history_config.txt').read_text().strip()=='perceptual-framesamp-modul.yaml'
    log=(out/'server.log').open('w')
    server=subprocess.Popen([PY,'-u',str(RUN/'serve_seeded.py'),'--checkpoint',str(ckpt),'--port',str(port),
        '--context',str(context),'--seed',str(seed)],cwd=POLICY,
        env={**env,'E4B_PROBE_DIR':str(out/'inference_audit')},stdout=log,stderr=subprocess.STDOUT)
    try:
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline=time.monotonic()+600
        while True:
            if server.poll() is not None:raise RuntimeError(f'{label}: server exited')
            try:
                with opener.open(f'http://127.0.0.1:{port}/healthz',timeout=2) as response:
                    if response.read()==b'OK\n':break
            except OSError:pass
            if time.monotonic()>deadline:raise TimeoutError(label)
            time.sleep(2)
        if seed==7:
            with (out/'phase_probe.log').open('w') as f:
                subprocess.run([PY,'-u',str(RUN/'phase_probe.py'),'--port',str(port),'--context',str(context),
                    '--out',str(out/'phase_probe.json')],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=900,check=True)
            rows=json.loads((out/'phase_probe.json').read_text())['records']
            for i,row in enumerate(rows):
                audit=json.loads((out/'inference_audit'/f'infer_{i:03d}.json').read_text())
                assert audit['selected_step']==row['timestep'] and audit['exec_start_idx']==30
                assert audit['history_inputs']['static_image_emb']['shape']==[512,2048]
                valid=min(row['timestep']+1,32)*16
                expected_mask=bytes([1])*valid+bytes([0])*(512-valid)
                assert audit['history_inputs']['static_mask']['sha256']==hashlib.sha256(expected_mask).hexdigest()
                if row['timestep'] in (30,164):
                    before=json.loads((ROOT/'runs/harvestmem_v3_S2_count_pipeline_20261116/worker_sampler_before.json').read_text())
                    worker=next(x for x in before if x['timestep']==row['timestep'])['worker']
                    for key in ('static_pos_emb','static_state_emb','static_mask'):
                        assert audit['history_inputs'][key]['sha256']==worker[key]['sha256'],key
        episode_out=out/'closed_loop'
        episode_out.mkdir()
        with (episode_out/'client.log').open('w') as f:
            subprocess.run([SIM,'-u',str(ROOT/'scripts/harvestmem_v3/eval_episode.py'),
                '--port',str(port),'--task','count','--episode','0','--split','train','--seed','4100000',
                '--arm','k0','--checkpoint',str(ckpt),'--context',str(context),'--out',str(episode_out)],
                cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=1200,check=True)
        result=json.loads((episode_out/'result.json').read_text())
        assert not result['error'],result['error']
        assert result['N']==2 and result['seed']==4100000
        assert result['planner_calls']==0 and not result['enforce_stop']
        assert result['self_checks']['count_shield']=='fixed_v2'
        assert result['self_checks']['count_false_bottom']=='fixed_v2_r12'
        row={'label':label,'policy_seed':seed,'gpu':gpu,'checkpoint':str(ckpt),
             **{k:result[k] for k in ('outcome','steps','N','n_in_basket','reason','wall_s')},'result':str(episode_out/'result.json')}
        (out/'finished.json').write_text(json.dumps(row,indent=2))
        print(json.dumps(row),flush=True)
        if label=='trained_seed7' and result['outcome']!='success':
            interventions=[]
            for point in ('approach','continue','stop'):
                probe_out=out/f'handoff_{point}'
                probe_out.mkdir()
                with (probe_out/'client.log').open('w') as f:
                    subprocess.run([SIM,'-u',str(RUN/'handoff_probe.py'),'--port',str(port),
                        '--task','count','--point',point,'--context',str(context),'--out',str(probe_out)],
                        cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=1200,check=True)
                probe=json.loads((probe_out/'result.json').read_text())
                assert not probe['error'] and probe['N']==2
                assert probe['planner_calls']==0 and not probe['enforce_stop']
                interventions.append(probe)
                print(json.dumps(probe),flush=True)
            row['expert_prefix_diagnostics']=interventions
        return row
    finally:
        if server.poll() is None:
            server.terminate()
            try:server.wait(timeout=15)
            except subprocess.TimeoutExpired:server.kill();server.wait()
        log.close()


def main():
    original=json.loads((RUN/'source_hashes.json').read_text())
    for path,digest in original.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
    spec=json.loads((RUN/'spec.json').read_text())
    ckpt=Path('/media/fulei/fuleivla/ecm_vla/runs/harvestmem_v3_S2_count_single_balanced_20261116/ckpt/mme_vla_suite/k0_count_balanced/399')
    metadata=json.loads((ckpt/'_CHECKPOINT_METADATA').read_text())
    assert metadata['commit_timestamp_nsecs'] is not None
    jobs=[('trained_seed7',ckpt,7,0),('trained_seed17',ckpt,17,1),('trained_seed37',ckpt,37,2),
          ('baseline_seed7',Path(spec['init_checkpoint']),7,3)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(evaluate,*job) for job in jobs]
        rows=[f.result() for f in futures]
    trained=[r for r in rows if r['label'].startswith('trained')]
    summary={'rows':rows,'trained_successes':sum(r['outcome']=='success' for r in trained),
             'trained_trials':len(trained),'scene_and_termination_hashes_unchanged':True}
    (RUN/'validation_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'0','XLA_PYTHON_CLIENT_PREALLOCATE':'false',
         'OPENPI_DATA_HOME':str(ROOT.parent/'acm_vla/cache/openpi'),'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2',
         'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':f'{POLICY}/src:{POLICY}/packages/openpi-client/src:{ROOT}/src:{ROOT}/scripts'}
    with (RUN/'logs/phase_loss_probe.log').open('w') as log:
        subprocess.run([PY,'-u',str(ROOT/'runs/harvestmem_v3_S2_count_pipeline_20261116/probe.py'),
            '--label','fit_actual_training','--checkpoint',str(ckpt),'--dtype','bfloat16','--legacy-worker-history'],
            cwd=POLICY,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=900,check=True)


if __name__=='__main__':main()

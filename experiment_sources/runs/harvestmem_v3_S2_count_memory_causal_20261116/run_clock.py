"""One bounded follow-up on temporal positions, with unchanged frozen model."""
import json,os,subprocess,time,urllib.request
from validate import ROOT,RUN,POLICY,PY,CKPT,protected
lane=RUN/'clock';lane.mkdir(exist_ok=False)
context=lane/'context.json';control=lane/'control.json';port=35210
spec={'reason':'Visual-history replacement can still complete or stop after one fruit; distinguish temporal coordinates from counting visual events.',
      'seeds':[7,37,87],'current_steps':[164,297],'visual_conditions':['full','tile_current'],
      'temporal_endpoints':[None,164,297],'mapping':'round(original_frame_id * endpoint / current_step)',
      'changes_only_history_positions_and_declared_visual_ablation':True,'closed_loop':False,
      'corrected_donor_sampling':'Use floor(linspace(0, donor_endpoint, n_frames))[:-1] exactly matching the native sampler; last slot retains live current frame. Same-count donor at its native time must equal full bitwise.',
      'supersedes':'matched_probe.json pilot used n_frames-1 past samples including donor endpoint, causing resampling confound; do not use pilot for semantic conclusions.'}
(lane/'predeclared.json').write_text(json.dumps(spec,indent=2))
count=protected()
env={**os.environ,'CUDA_VISIBLE_DEVICES':'0','XLA_PYTHON_CLIENT_PREALLOCATE':'false',
     'OPENPI_DATA_HOME':str(ROOT.parent/'acm_vla/cache/openpi'),'PYTHONDONTWRITEBYTECODE':'1',
     'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2',
     'PYTHONPATH':f'{POLICY}/src:{POLICY}/examples/robomme:{POLICY}/packages/openpi-client/src:{ROOT}:{ROOT}/src:{ROOT}/scripts:{ROOT}/scripts/harvestmem_v3'}
env.pop('XLA_PYTHON_CLIENT_MEM_FRACTION',None)
with (lane/'server.log').open('w') as log:
    server=subprocess.Popen([PY,'-u',str(RUN/'serve_clock.py'),'--checkpoint',str(CKPT),'--port',str(port),
        '--context',str(context),'--seed','7','--intervention','full','--control',str(control),
        '--audit',str(lane/'memory_audit.jsonl')],cwd=POLICY,env=env,stdout=log,stderr=subprocess.STDOUT)
    try:
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}));deadline=time.monotonic()+600
        while True:
            if server.poll() is not None:raise RuntimeError('clock server exited')
            try:
                with opener.open(f'http://127.0.0.1:{port}/healthz',timeout=2) as response:
                    if response.read()==b'OK\n':break
            except OSError:pass
            if time.monotonic()>deadline:raise TimeoutError('server startup')
            time.sleep(2)
        with (lane/'corrected_matched.log').open('w') as f:
            subprocess.run([PY,'-u',str(RUN/'matched_probe.py'),'--port',str(port),'--context',str(context),
                '--control',str(control),'--out',str(RUN/'matched_probe_corrected.json')],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=1200,check=True)
        with (lane/'client.log').open('w') as f:
            subprocess.run([PY,'-u',str(RUN/'clock_probe.py'),'--port',str(port),'--context',str(context),
                '--control',str(control),'--out',str(RUN/'clock_probe.json')],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=1200,check=True)
        assert protected()==count
    finally:
        if server.poll() is None:
            server.terminate()
            try:server.wait(timeout=15)
            except subprocess.TimeoutExpired:server.kill();server.wait()
print('Clock intervention completed',flush=True)

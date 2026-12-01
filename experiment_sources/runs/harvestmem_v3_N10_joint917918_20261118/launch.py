from pathlib import Path
import json,hashlib,subprocess,os,concurrent.futures
out=Path(__file__).resolve().parent
prior=out.parent/'harvestmem_v3_N10_recovery_20261118'
sim='/media/fulei/fuleivla/robomme_benchmark/.venv/bin/python'
train=json.loads((prior/'outcome.json').read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
p=prior/'checkpoints/recovery_400.npz';assert sha(p)==train['checkpoint_hashes']['recovery']
modes={'model':[],'expert':[],'J2':[2],'J5':[5],'J123':[1,2,3],'all_except_J2':[1,3,4,5,6,7]}
prot=dict(source=str(prior),checkpoint=str(p),checkpoint_sha256=sha(p),events=[917,918],offsets=[16,32,64],noise_seed=37,modes=modes,
  native=[40,.05,.05,.03],execution='observed model actions, replay-verified; forked expert full return until native40. Hybrid only for original 16-command query, no later open-loop hybrid. One-step expert also evaluated from every model pre-action posture.',
  probe='same actual state and live causal history, prior training arms + original gate-off, seeds7/37/101/202/303/404 with query-folded noise')
(out/'protocol.json').write_text(json.dumps(prot,indent=2))
def one(arg):
    event,offset,gpu=arg
    env=dict(os.environ,PYTHONPATH=str(prior/'scripts'),CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2')
    with (out/f'{event}_{offset}.log').open('w') as f:
        return subprocess.run([sim,'-u',str(out/'branches.py'),str(event),str(offset)],env=env,stdout=f,stderr=subprocess.STDOUT).returncode
with concurrent.futures.ThreadPoolExecutor(4) as pool:
    codes=list(pool.map(one,[(event,offset,i%4) for i,(event,offset) in enumerate((e,o) for o in prot['offsets'] for e in prot['events'])]))
(out/'branch_status.json').write_text(json.dumps(codes))

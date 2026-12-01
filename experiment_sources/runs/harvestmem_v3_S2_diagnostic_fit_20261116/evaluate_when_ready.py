"""Finish this bounded experiment after committed checkpoints appear."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

RUN = Path('/media/fulei/fuleivla/ecm_vla/runs/harvestmem_v3_S2_diagnostic_fit_20261116')
specs = [('fit600', RUN/'ckpt/mme_vla_suite/k0_smallfit/599', (0,1), 29730),
         ('startfit128', RUN/'start_ckpt/mme_vla_suite/k0_startfit/127', (6,7), 29740)]


def evaluate(spec):
    label, ckpt, gpus, port = spec
    deadline = time.monotonic()+3600
    while not (ckpt/'_CHECKPOINT_METADATA').exists():
        if time.monotonic()>deadline: raise TimeoutError(str(ckpt))
        time.sleep(5)
    assert (ckpt.parent/'history_config.txt').read_text() == 'perceptual-framesamp-modul.yaml'
    assert (ckpt/'assets/robomme/norm_stats.json').exists()
    processes = []
    for i,task in enumerate(('count','occluded_ripe')):
        f=(RUN/'logs'/f'{label}_{task}.log').open('w')
        p=subprocess.Popen(['python3','-u',str(RUN/'run_evaluation.py'),'--checkpoint',str(ckpt),
            '--label',label,'--task',task,'--gpu',str(gpus[i]),'--port',str(port+i)],
            stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        processes.append((p,f,task))
        print(label,task,p.pid,flush=True)
    results={}
    for p,f,task in processes:
        results[task]=p.wait(timeout=2400)
        f.close()
    (RUN/f'{label}_evaluation_exit.json').write_text(json.dumps(results))
    print(label,results,flush=True)


with ThreadPoolExecutor(max_workers=2) as pool:
    for future in [pool.submit(evaluate,s) for s in specs]:
        future.result()

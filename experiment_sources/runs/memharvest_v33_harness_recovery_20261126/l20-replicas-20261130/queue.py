"""Continue the existing journal evaluation plan with validated L20 replicas."""
from pathlib import Path
import datetime
import fcntl
import importlib.util
import json
import os
import subprocess
import sys
import time

ROOT=Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_harness_recovery_20261126/l20-replicas-20261130')
BASE=ROOT.parent
SOURCE=ROOT/'source'
PLANS={'0':BASE/'plans/plan_0mm_9.json','18':BASE.parent/'memharvest_v33_dagger_ft20k_20261126/interim-6000-20261126/plan.json','54':BASE/'plans/plan_ood_54.json'}
FIELDS=['name','mode','model','folder','plan_kind','isolation','disable','noise','pure']


def jobs():
    script=(BASE/'run_journal_closure.sh').read_text()
    return [dict(zip(FIELDS,line.split('|'))) for line in script.split("done <<'QUEUE'\n",1)[1].split('\nQUEUE',1)[0].splitlines()]


def command(job):
    model=BASE.parent/job['model']/job['folder']
    args=['/usr/bin/python3','-B','-u',str(SOURCE/'run.py'),'--name','source-v3/journal-closure/'+job['name'],'--plan',str(PLANS[job['plan_kind']]),'--checkpoint-dir',str(model/'checkpoints/20000'),'--assets-dir',str(model/'assets'),'--checkpoint-step','20000','--policy-mode',job['mode'],'--isolation-mode',job['isolation'],'--vlm-gpu','3','--policy-gpu','6','--isolated-sam3']
    if job['mode'] not in ('vanilla','ph_only'):args+=['--geo-stats',str(model/'assets/geo_stats.json')]
    if job['disable']:args+=['--disable']+job['disable'].split()
    if float(job['noise']):args+=['--depth-noise-mm',job['noise']]
    if job['pure']=='true':args+=['--pure-vla']
    return args


def status(value,**extra):
    p=ROOT/'queue-status.json';q=p.with_suffix('.pending')
    q.write_text(json.dumps(dict(status=value,time=datetime.datetime.now().isoformat(),pid=os.getpid(),**extra),indent=2));q.replace(p)


def check():
    sys.path.insert(0,str(SOURCE))
    spec=importlib.util.spec_from_file_location('replica_runner',SOURCE/'run.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    for job in jobs():
        args=module.parse_args(command(job)[4:]);assert args.policy_gpu=='6' and args.vlm_gpu=='3'
        for worker in range(8):
            cmd=module.evaluation_command(args,worker,args.checkpoint_dir)
            assert cmd[cmd.index('--workers')+1]=='8'
            assert cmd[cmd.index('--worker')+1]==str(worker)
            assert cmd[cmd.index('--policy-url')+1].endswith(':23857' if worker<4 else ':23860')
    print('COMMAND_AND_SHARD_TESTS_PASSED',flush=True)


def main():
    check()
    if '--check' in sys.argv:return
    lock=(BASE/'source-v3/journal-closure.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    completed=[];skipped=[]
    try:
        for job in jobs():
            scope=BASE/'source-v3/journal-closure'/job['name']
            if (scope/'comparison.json').exists():
                skipped.append(job['name']);continue
            assert not scope.exists(),f'Existing incomplete group requires review: {scope}'
            started=time.monotonic()
            with (ROOT/(job['name']+'.log')).open('w',buffering=1) as log:
                proc=subprocess.Popen(command(job),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                status('RUNNING',job=job['name'],child_pid=proc.pid,policy_gpus=[6,5],perception_gpu=3,workers=8,completed=completed,skipped=skipped)
                rc=proc.wait()
            assert rc==0,(job['name'],rc)
            report=json.loads((scope/'comparison.json').read_text());gate=json.loads((scope/'replica-equivalence.json').read_text())
            assert report['status']=='COMPLETED' and gate['status']=='PASSED'
            assert report['candidate']['n']==len(json.loads(PLANS[job['plan_kind']].read_text()))
            completed.append(dict(name=job['name'],elapsed_s=round(time.monotonic()-started,3),metrics=report['candidate']))
        status('COMPLETED',completed=completed,skipped=skipped)
    except BaseException as error:
        status('FAILED',error=repr(error),completed=completed,skipped=skipped)
        raise


if __name__=='__main__':main()

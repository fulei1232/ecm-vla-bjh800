from common import *
import subprocess,time
sim=ROOT.parent/'robomme_benchmark/.venv/bin/python';children=[];handles=[];workers=8
try:
    spec=json.loads((RUN/'protocol.json').read_text());remaining=RUN/'teacher_remaining.json'
    write_json(remaining,[r for r in spec['train'] if not (RUN/'teachers'/f"event_{r['id']:04d}.json").exists()])
    for i in range(workers):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i%4),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        log=(RUN/'logs'/f'teachers_resume_{i}.log').open('a');handles.append(log)
        children.append(subprocess.Popen([str(sim),'-u',str(RUN/'scripts/teachers.py'),'--worker',str(i),'--workers',str(workers),'--rows',str(remaining)],env=env,stdout=log,stderr=subprocess.STDOUT))
    while any(p.poll() is None for p in children):
        assert all(p.poll() in (None,0) for p in children),[p.poll() for p in children]
        write_json(RUN/'status.json',dict(phase='teacher_collection',completed=len(list((RUN/'teachers').glob('*.json'))),total=320,pids=[p.pid for p in children],time=time.time()))
        time.sleep(20)
    assert all(p.returncode==0 for p in children)
    results=[json.loads(p.read_text()) for p in (RUN/'teachers').glob('*.json')];assert len(results)==320
    write_json(RUN/'teacher_summary.json',dict(total=len(results),continue_usable=sum(r['continue_teacher']['usable'] for r in results),stop_native40=sum(r['stop_teacher']['native_finish'] for r in results),rejected=[r['row']['id'] for r in results if not r['continue_teacher']['usable'] or not r['stop_teacher']['native_finish']]))
    write_json(RUN/'status.json',dict(phase='teachers_complete',time=time.time()))
except BaseException as e:
    write_json(RUN/'status.json',dict(phase='failed',stage='teacher_collection',error=repr(e),time=time.time()));raise
finally:
    for p in children:
        if p.poll() is None:p.terminate()
    for f in handles:f.close()

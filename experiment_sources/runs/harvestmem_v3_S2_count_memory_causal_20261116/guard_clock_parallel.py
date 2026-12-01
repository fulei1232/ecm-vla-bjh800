"""Use the now-free GPU 0 while the primary guarded validation finishes on GPU 1."""
import datetime,json,os,signal,subprocess,time
from pathlib import Path
RUN=Path('/media/fulei/fuleivla/ecm_vla/runs/harvestmem_v3_S2_count_memory_causal_20261116')
state={'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
       'occupier_owner':'primary guard.py; final task audit verifies restoration'}
child=None
def interrupted(signum,frame):raise KeyboardInterrupt(signum)
for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,interrupted)
try:
    primary=json.loads((RUN/'fit_state.json').read_text())
    pid=primary['validation_pid']
    assert str(RUN/'validate.py').encode() in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    assert primary['validation_returncode'] is None
    memory=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).splitlines()
    assert int(memory[0])<1024,memory
    with (RUN/'logs/clock_validation.log').open('w') as log:
        child=subprocess.Popen(['python3','-u',str(RUN/'run_clock.py')],stdout=log,stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL,start_new_session=True)
        state['pid']=child.pid;(RUN/'clock_state.json').write_text(json.dumps(state,indent=2))
        state['returncode']=child.wait(timeout=1800)
        assert state['returncode']==0
    state['completed']=True
except BaseException as e:
    state['error']=repr(e);raise
finally:
    if child is not None and child.poll() is None:
        os.killpg(child.pid,signal.SIGTERM)
        try:child.wait(timeout=15)
        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
    state['ended_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    (RUN/'clock_state.json').write_text(json.dumps(state,indent=2));print(json.dumps(state),flush=True)

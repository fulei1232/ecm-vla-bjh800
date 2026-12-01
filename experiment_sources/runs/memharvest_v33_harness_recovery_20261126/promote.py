"""Install the tested recovery profile and restart only the idle interactive simulator."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.request

REPO = Path('/media/fulei/fuleivla/ecm_vla')
BASE = REPO/'runs/memharvest_v33_harness_recovery_20261126'
TRAIN = REPO/'runs/memharvest_v33_dagger_ft20k_20261126'
PROD = REPO/'harvest_agent/v33'
FILES = ['vla_executor.py','online_perception.py','harness/compiler.py',
         'harness/runtime.py','harness/memory.py','recovery.py']
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def write(path, data):
    temp=path.with_suffix('.pending')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    temp.replace(path)


def ui_state():
    with OPENER.open('http://127.0.0.1:23849/api/state', timeout=5) as response:
        return json.load(response)


def main():
    report=json.loads((BASE/'fixed-chunk-v2-18/comparison.json').read_text())
    old,new=report['baseline'],report['candidate']
    assert new['n']==18 and new['strict_success']>=old['strict_success']
    assert new['wrong_pick']==new['collateral_detachment']==new['false_success_reports']==0
    assert new['returned_open']==18
    assert all(p['initial_inputs_identical'] for p in report['paired'])
    for name in FILES:
        dest=PROD/name
        if name=='recovery.py':
            assert not dest.exists(), 'Unrelated recovery.py already exists'
        else:
            assert dest.read_bytes()==(TRAIN/'evaluation/source/runtime'/name).read_bytes(), name
    before=ui_state()
    deadline=time.monotonic()+600
    while before['phase'] not in ('idle','finished','failed'):
        assert time.monotonic()<deadline, 'Interactive job is still active'
        time.sleep(5)
        before=ui_state()
    pid=829900
    proc=Path('/proc')/str(pid)
    argv=proc.joinpath('cmdline').read_bytes().decode().rstrip('\0').split('\0')
    assert str(PROD/'interactive/server.py') in argv and '23849' in argv
    assert os.getpgid(pid)==pid
    env=dict(s.split('=',1) for s in proc.joinpath('environ').read_bytes().decode().split('\0') if '=' in s)
    env.update(http_proxy='http://192.168.32.28:18000',https_proxy='http://192.168.32.28:18000',
               NO_PROXY='127.0.0.1,localhost',no_proxy='127.0.0.1,localhost')
    cwd=os.readlink(proc/'cwd')
    backup=BASE/'deployment-backup'
    backup.mkdir(exist_ok=False)
    write(backup/'ui-state.json', before)
    previous={}
    for name in FILES:
        if (PROD/name).exists():
            p=backup/name
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes((PROD/name).read_bytes())
            previous[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    manifest=dict(status='INSTALLING',time=datetime.now(timezone.utc).isoformat(),
        previous_sha256=previous,source='release',checkpoint_used_for_validation=6000,
        adaptive_chunks_default=False,full_vla_control=True,old_ui_pid=pid,
        test_summary=dict(unit_passed=14,regression_passed=35),
        compatibility='No-perceptor legacy modes disable unavailable visual checks; perception-enabled defaults match the tested profile.')
    write(BASE/'deployment.json',manifest)
    try:
        for name in FILES:
            dest=PROD/name
            temp=dest.with_suffix('.recovery-pending')
            temp.write_bytes((BASE/'release'/name).read_bytes())
            temp.replace(dest)
    except BaseException:
        for name in FILES:
            if name in previous:
                (PROD/name).write_bytes((backup/name).read_bytes())
            elif (PROD/name).exists():
                (PROD/name).unlink()
        raise
    manifest['installed_sha256']={name:hashlib.sha256((PROD/name).read_bytes()).hexdigest() for name in FILES}
    manifest['status']='RESTARTING_IDLE_UI'
    write(BASE/'deployment.json',manifest)
    # Recheck immediately before stopping the observed idle process.
    assert ui_state()['phase'] in ('idle','finished','failed')
    os.killpg(pid, signal.SIGTERM)
    deadline=time.monotonic()+90
    while time.monotonic()<deadline:
        with socket.socket() as s:
            closed=s.connect_ex(('127.0.0.1',23849))!=0
        used=int(subprocess.check_output(['nvidia-smi','-i','7','--query-gpu=memory.used',
                                         '--format=csv,noheader,nounits'],text=True).strip())
        if closed and used<128:
            break
        time.sleep(2)
    else:
        raise RuntimeError('Old UI resources have not been released')
    with (BASE/'interactive-recovery.log').open('ab') as log:
        child=subprocess.Popen(argv,env=env,cwd=cwd,stdin=subprocess.DEVNULL,
                               stdout=log,stderr=log,start_new_session=True)
    manifest['new_ui_pid']=child.pid
    write(BASE/'deployment.json',manifest)
    deadline=time.monotonic()+900
    while time.monotonic()<deadline:
        assert child.poll() is None, 'New UI process exited'
        try:
            state=ui_state()
            if state['phase']=='idle':
                manifest.update(status='ACTIVE',ui_state=state,time=datetime.now(timezone.utc).isoformat())
                write(BASE/'deployment.json',manifest)
                return
            assert state['phase']!='failed', state
        except (OSError,ValueError):
            pass
        time.sleep(5)
    raise TimeoutError('New UI did not become ready')


if __name__=='__main__':
    main()

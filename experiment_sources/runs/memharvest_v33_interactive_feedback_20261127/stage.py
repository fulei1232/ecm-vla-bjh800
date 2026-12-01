import json
import os
from pathlib import Path
import subprocess
import urllib.request

repo = Path('/media/fulei/fuleivla/ecm_vla')
root = repo/'runs/memharvest_v33_interactive_feedback_20261127'
candidate = root/'candidate'
env = os.environ.copy()
env.update(PYTHONPATH=':'.join(map(str,[candidate,repo/'harvest_agent/v33/interactive',repo/'runs/memharvest_v33_collection_v2_20261124/source',
    repo/'harvest_agent/v33',repo/'cache/memharvest_v33/simulation/mujoco_orchard',
    repo/'cache/memharvest_v33/simulation/venv/lib/python3.12/site-packages'])),
    CUDA_VISIBLE_DEVICES='5', MUJOCO_GL='egl', MUJOCO_EGL_DEVICE_ID='5',
    OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false',
    PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', VLLM_CACHE_ROOT=str(repo/'cache/memharvest_v33/vllm-cache'))
try:
    urllib.request.urlopen('http://127.0.0.1:23861/api/state',timeout=2)
except OSError:
    with (root/'stage.log').open('ab') as log:
        process = subprocess.Popen(['python3','-u',str(candidate/'interactive/server.py'),'--repo',str(repo),
            '--host','127.0.0.1','--port','23861'],cwd=repo,env=env,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (root/'stage.pid').write_text(str(process.pid))
    print(json.dumps(dict(pid=process.pid,url='http://127.0.0.1:23861')))
else:
    raise SystemExit('New port already serves HTTP; inspect it before replacing anything.')

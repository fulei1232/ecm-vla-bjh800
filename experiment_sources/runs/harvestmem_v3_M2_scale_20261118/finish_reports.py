"""Finish the registered report after the background pipeline completes."""
from pathlib import Path
import json, subprocess, time

run = Path(__file__).resolve().parent
sim = '/media/fulei/fuleivla/robomme_benchmark/.venv/bin/python'
while True:
    state = json.loads((run/'pipeline_status.json').read_text())
    if state['phase'] == 'failed':
        raise RuntimeError(state)
    if state['phase'] == 'complete':
        break
    time.sleep(30)
for executable, script in [('python3', 'report.py'), (sim, 'plot.py'), ('python3', 'archive.py')]:
    subprocess.run([executable, str(run/script)], check=True)
(run/'reports_complete.json').write_text(json.dumps({'complete': True, 'time': time.time()}, indent=2))

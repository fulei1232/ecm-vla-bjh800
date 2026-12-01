from pathlib import Path
import hashlib,json,subprocess,time
out=Path(__file__).resolve().parent
while True:
    state=json.loads((out/'status.json').read_text())
    if state['phase']=='error':raise RuntimeError(state)
    if state['phase']=='complete' and (out/'extras_complete.json').exists():break
    print('WAIT',len(list(out.glob('*/branches.json'))),'/11',flush=True);time.sleep(30)
sim='/media/fulei/fuleivla/robomme_benchmark/.venv/bin/python'
for script in ('analyze.py','report.py','plot.py'):
    with (out/f'{script}.log').open('w') as log:subprocess.run([sim,str(out/script)],stdout=log,stderr=subprocess.STDOUT,check=True)
p=json.loads((out/'protocol.json').read_text());source=Path(p['source'])
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
protected=json.loads((source/'protected.json').read_text())+json.loads((source/'script_manifest.json').read_text())
protected+=list(p['weights'].values())
for x in protected:assert sha(x['path'])==x['sha256'],x['path']
bank=json.loads((source/'samples/audit.json').read_text());assert sha(source/'samples/bank.pkl')==bank['sha256']
for c in p['cases']:assert sha(Path(c['source'])/'steps.jsonl')==c['sha256']
audit=dict(protected_files=len(protected),checkpoints_unchanged=True,source_bank_unchanged=True,source_traces_unchanged=True,
    scripts=[dict(path=str(x),sha256=sha(x)) for x in sorted(out.glob('*.py'))],no_training=True)
(out/'final_integrity.json').write_text(json.dumps(audit,indent=2))
reports=source.parent.parent/'reports'
for name in ['harvestmem_v3_N10_L2_1239_diagnosis_20261118_report.txt','harvestmem_v3_N10_L2_1239_diagnosis_20261118.png']:
    src=out/name;dst=reports/name
    if dst.exists():assert dst.read_bytes()==src.read_bytes(),dst
    else:dst.write_bytes(src.read_bytes())
print('FINALIZED',json.dumps({n:sha(out/n) for n in ['result.json','harvestmem_v3_N10_L2_1239_diagnosis_20261118_report.txt','harvestmem_v3_N10_L2_1239_diagnosis_20261118.png']}),flush=True)

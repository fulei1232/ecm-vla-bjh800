"""Small checks for the experimental branch, including deliberately wrong targets."""
from common import *
import tempfile
import numpy as np
import report


def self_check():
    spec = json.loads((RUN/'protocol.json').read_text())
    expected = set((layout,number) for layout,n in enumerate(spec['slots']) for number in range(1,n+1))
    all_seeds = []
    for key,n in [('training',50),('probe',5),('evaluation',20)]:
        rows = spec[key]
        assert set((r['layout'],r['number']) for r in rows)==expected
        assert all(sum((r['layout'],r['number'])==g for r in rows)==n for g in expected)
        all_seeds.append({r['geometry_seed'] for r in rows})
        for layout in range(3):
            for rep in range(n):
                group = [r for r in rows if r['layout']==layout and r['repetition']==rep]
                assert len({(r['geometry_seed'],r['noise_seed']) for r in group})==1
    assert all(not all_seeds[i]&all_seeds[j] for i in range(3) for j in range(i))
    im = np.zeros((64,64,3),np.uint8)
    assert np.array_equal(mark(im,[-1,-1,0]),im)
    marked = mark(im,[32,32,16])
    assert marked.sum()>0 and im.sum()==0
    assert prompt(1).replace('number 1','number 2')==prompt(2)
    old = report.RUN
    with tempfile.TemporaryDirectory() as tmp:
        report.RUN = Path(tmp)
        fake = dict(spec, slots=[2], probe=[dict(id=2*r+i,layout=0,number=i+1,repetition=r) for r in range(5) for i in range(2)],
            evaluation=[dict(id=20*i+r,layout=0,number=i+1,repetition=r) for i in range(2) for r in range(20)])
        write_json(report.RUN/'protocol.json',fake)
        for row in fake['probe']:
            path = (np.arange(16)[:,None]*np.asarray([[.001*(1 if row['number']==1 else -1),0,.001]])).tolist()
            record = dict(row=row,initial_sha256='same',first16_tcp=path)
            write_json(report.RUN/'probes'/f"case_{row['id']:05d}.json",record)
            write_json(report.RUN/'evals/number/probe'/f"case_{row['id']:05d}.json",record)
        assert report.check_one('number')['passed']
        for row in fake['probe']:
            other = json.loads((report.RUN/'probes'/f"case_{row['id']^1:05d}.json").read_text())
            write_json(report.RUN/'evals/number/probe'/f"case_{row['id']:05d}.json",dict(other,row=row))
        assert report.check_one('number')['rate']==0
        for row in fake['evaluation']:
            rep = row['repetition']
            write_json(report.RUN/'evals/number/closed'/f"case_{row['id']:05d}.json",dict(row=row,
                planner_calls=0,correct_picked=rep<19,specified_in_basket=rep<18,failure_reason='test'))
        assert report.check_two('number')['passed']
        path = report.RUN/'evals/number/closed/case_00000.json'
        record = json.loads(path.read_text())
        record['specified_in_basket'] = False
        write_json(path,record)
        assert not report.check_two('number')['passed']
    report.RUN = old
    print('SELF_CHECK_OK: matched seeds, disjoint splits, markers, target-swap negative control, 19/20 and 18/20 thresholds',flush=True)


if __name__=='__main__':
    self_check()

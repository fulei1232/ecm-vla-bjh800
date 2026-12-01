import numpy as np
from collections import defaultdict

class Sampler:
    def __init__(self,records):
        self.records=records;self.pools={};self.replay={}
        for i,r in enumerate(records):
            if r['kind']=='legacy':self.replay.setdefault(r['label'],[]).append(i)
            else:self.pools.setdefault(r['kind'],{}).setdefault(r['N'],{}).setdefault(r['layout'],[]).append(i)
        assert all(k in self.pools for k in ('paired_continue','native_continue','full_stop','recovery'))
        assert all(set(self.pools[k])==set(range(2,11)) for k in ('paired_continue','native_continue','full_stop'))
    def draw(self,rng,kind):
        ns=sorted(self.pools[kind]);n=int(rng.choice(ns));layouts=sorted(self.pools[kind][n]);layout=layouts[int(rng.integers(len(layouts)))];return int(rng.choice(self.pools[kind][n][layout]))
    def batch(self,step):
        rng=np.random.default_rng(np.random.SeedSequence([42,step]));ids=[]
        for label in ('continue','stop'):
            pool=self.replay[label];weight=np.asarray([self.records[i]['weight'] for i in pool],float);ids.append(int(rng.choice(pool,p=weight/weight.sum())))
            kinds=['paired_continue']*4+['native_continue']*3 if label=='continue' else ['full_stop']*5+['recovery']*2
            ids.extend(self.draw(rng,k) for k in kinds)
        ks=[]
        for i in ids:
            r=self.records[i];n=r['N']
            if r['kind']=='legacy':ks.append(9 if r['label']=='continue' else 10)
            else:ks.append(int(rng.integers(0,n)) if r['label']=='continue' else int(rng.integers(n,11)))
        assert sum(self.records[i]['label']=='continue' for i in ids)==8
        assert all((k<self.records[i]['N'])==(self.records[i]['label']=='continue') for i,k in zip(ids,ks))
        return ids,ks

OriginalSampler = Sampler

class Sampler(OriginalSampler):
    def __init__(self,records,arm=None):
        super().__init__(records)
        if arm is None:
            from common import RUN
            import json
            arm=json.loads((RUN/'protocol.json').read_text())['arm']
        self.arm=arm
        self.native={}
        for i,r in enumerate(records):
            if r['kind']=='model_stop':
                phase='initial' if r['offset']==0 else 'return_hold'
                self.native.setdefault(r['N'],{}).setdefault(phase,{}).setdefault(r['layout'],[]).append(i)
    def batch(self,step):
        ids,ks=super().batch(step)
        if self.arm=='control':return ids,ks
        assert self.arm=='coverage'
        rng=np.random.default_rng(np.random.SeedSequence([9042,step]))
        for j,slot in enumerate((11,12,13,14)):
            n=self.records[ids[slot]]['N'];phases=self.native.get(n)
            if not phases:continue
            phase=('initial','return_hold')[(step+j)%2]
            if phase not in phases:phase=sorted(phases)[0]
            layouts=sorted(phases[phase]);layout=layouts[int(rng.integers(len(layouts)))]
            ids[slot]=int(rng.choice(phases[phase][layout]))
            assert self.records[ids[slot]]['N']<=ks[slot]
        return ids,ks

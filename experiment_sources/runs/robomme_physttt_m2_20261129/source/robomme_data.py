"""Direct, read-only RoboMME HDF5 loading; all derived metadata stays in M2."""
from pathlib import Path
import json, hashlib
from concurrent.futures import ThreadPoolExecutor
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path('/media/fulei/jlu/SpatialMemoryVLA/datasets/robomme_preprocessed_data')
TASKS = ('VideoUnmask','ButtonUnmask','VideoUnmaskSwap','BinFill','PickHighlight','MoveCube')
ACTION_HORIZON, EXEC_HORIZON, ACTION_DIM, STATE_DIM, TOKEN_LENGTH = 20,16,32,8,200
LENGTH = 8

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temporary.replace(path)

def causal_indices(t):
    if t < 0:
        raise ValueError('Negative episode frame')
    return np.r_[np.linspace(0,max(0,t-4),4,dtype=np.int32),
                 np.maximum(0,np.arange(t-3,t+1,dtype=np.int32))]

def normalize(x, stats):
    return ((x - np.asarray(stats['q01'],np.float32)) /
            (np.asarray(stats['q99'],np.float32)-np.asarray(stats['q01'],np.float32)+1e-6)*2-1).astype(np.float32)

def prepare():
    """Check EVERY timestep, not only the first episode, without decoding all RGB."""
    records, counts = [], {}
    destination=ROOT/'audit/motion'
    destination.mkdir(parents=True,exist_ok=True)
    for task in TASKS:
        count=dict(episodes=0,total_frames=0,demo_frames=0,execution_samples=0,replan_positions=0,
                   state_dim=8,action_dim=8,rgb_shape=[256,256,3],rgb_dtype='uint8')
        path=DATA/f'h5/record_dataset_{task}.h5'
        with h5py.File(path,'r') as f:
            episodes=sorted((x for x in f if x.startswith('episode_')),key=lambda x:int(x.split('_')[-1]))
            for ep in episodes:
                group=f[ep]
                indices=sorted(int(x.split('_')[-1]) for x in group if x.startswith('timestep_'))
                assert indices == list(range(len(indices))), (task,ep,'noncontiguous timesteps')
                n=len(indices)
                states=np.empty((n,8),np.float32); actions=np.empty((n,8),np.float32)
                demo=np.empty(n,bool)
                for t in indices:
                    ts=group[f'timestep_{t}']; obs=ts['obs']
                    assert obs['joint_state'].shape == (7,) and obs['gripper_state'].shape == (2,)
                    assert ts['action/joint_action'].shape == (8,)
                    states[t]=np.r_[obs['joint_state'][()],obs['gripper_state'][()][:1]]
                    actions[t]=ts['action/joint_action'][()]
                    demo[t]=ts['info/is_video_demo'][()]
                    for view in ('front_rgb','wrist_rgb'):
                        assert obs[view].shape==(256,256,3) and obs[view].dtype==np.uint8
                assert np.isfinite(states).all() and np.isfinite(actions).all()
                execution=np.flatnonzero(~demo)
                assert len(execution)>0
                start=int(execution[0])
                assert np.array_equal(demo,np.arange(n)<start), (task,ep,'demo/execution interleaved')
                prompt=group['setup/task_goal'][()][0].decode().lower()
                # Official builder supervises every execution frame, NOT every 16th frame.
                # The 16-frame horizon applies only to environment action execution.
                record=dict(task=task,episode=ep,length=n,exec_start=start,prompt=prompt,
                            h5=str(path),motion=str(destination/f'{task}_{ep}.npz'))
                np.savez(record['motion'],state=states,action=actions,is_demo=demo)
                records.append(record)
                count['episodes']+=1; count['total_frames']+=n; count['demo_frames']+=start
                count['execution_samples']+=n-start
                count['replan_positions']+=len(range(start,n,EXEC_HORIZON))
        counts[task]=count
        print(json.dumps({task:count}),flush=True)
    stats_bytes=(DATA/'meta/norm_stats.json').read_bytes()
    atomic_json(ROOT/'audit/dataset.json',dict(records=records,counts=counts,
        norm_stats_sha256=hashlib.sha256(stats_bytes).hexdigest(),action_horizon=20,
        execution_horizon=16,supervision_stride=1,history_length=8,normalization='q01/q99 after 7-joint delta',
        image_resize='official ResizeImages(224,224)',discrete_state_input=False))
    return records

class RoboMMEBatches:
    def __init__(self, workers=8):
        from openpi.models.tokenizer import PaligemmaTokenizer
        self.records=json.loads((ROOT/'audit/dataset.json').read_text())['records']
        self.stats=json.loads((DATA/'meta/norm_stats.json').read_text())['norm_stats']
        self.motion=[dict(np.load(r['motion'])) for r in self.records]
        self.files={t:h5py.File(DATA/f'h5/record_dataset_{t}.h5','r') for t in TASKS}
        self.pool=ThreadPoolExecutor(max_workers=workers)
        self.task_pairs=[]
        for task in TASKS:
            pairs=[(i,t) for i,r in enumerate(self.records) if r['task']==task
                   for t in range(r['exec_start'],r['length'])]
            self.task_pairs.append(np.asarray(pairs,np.int32))
        # With no discrete state/subgoal, the official MME tokenizer is identical to OpenPI.
        encoder=PaligemmaTokenizer(TOKEN_LENGTH)
        self.prompts=[encoder.tokenize(r['prompt'],state=None) for r in self.records]
        assert all(not m.all() for _,m in self.prompts), 'Prompt truncation'
        self.normalized=[normalize(m['state'],self.stats['state']) for m in self.motion]

    def sample_pairs(self,step,batch_size,seed):
        rng=np.random.default_rng(np.random.SeedSequence([seed,step,1]))
        tasks=np.tile(np.arange(6),(batch_size+5)//6)[:batch_size]
        rng.shuffle(tasks)
        return [self.task_pairs[k][rng.integers(len(self.task_pairs[k]))] for k in tasks]

    def read_window(self,pair):
        i,t=map(int,pair); r=self.records[i]; hist=causal_indices(t)
        ep=self.files[r['task']][r['episode']]
        unique={int(k):np.stack([ep[f'timestep_{k}/obs/{v}_rgb'][()] for v in ('front','wrist')])
                for k in np.unique(hist)}
        return np.stack([unique[int(k)] for k in hist])

    def batch(self,step,batch_size,seed,p_occ=.30,*,pairs=None):
        from openpi.models import model as api
        from openpi import transforms
        if pairs is None:
            pairs=self.sample_pairs(step,batch_size,seed)
        n=len(pairs)
        rgb=np.stack(list(self.pool.map(self.read_window,pairs)))
        labels=np.ones((n,8),np.float32)
        proprio=np.empty((n,8,17),np.float32)
        actions=np.zeros((n,20,32),np.float32); states=np.zeros((n,32),np.float32)
        tokens=[]; masks=[]; indices=[]
        rng=np.random.default_rng(np.random.SeedSequence([seed,step,2]))
        for b,(i,t) in enumerate(pairs):
            i,t=int(i),int(t); r=self.records[i]; hist=causal_indices(t)
            assert r['exec_start']<=t<r['length']
            norm=self.normalized[i]; delta=norm[hist]-norm[np.maximum(hist-1,0)]
            # A fixed evaluation budget, never the unknown future episode duration.
            progress=np.minimum(hist/1300.,1.).astype(np.float32)
            proprio[b]=np.c_[norm[hist],delta,progress]
            states[b,:8]=norm[t]
            tail=np.minimum(t+np.arange(20),r['length']-1)
            raw=self.motion[i]['action'][tail].copy()
            raw[:,:7]-=self.motion[i]['state'][t,:7]
            actions[b,:,:8]=normalize(raw,self.stats['actions'])
            tok,mask=self.prompts[i]; tokens.append(tok); masks.append(mask)
            indices.append(hist)
            if rng.random()<p_occ:
                k=int(rng.integers(1,3))
                labels[b,-k:]=0.
                if rng.random()<.5:
                    rgb[b,-k:]=0
                else:
                    h,w=map(int,rng.integers(160,257,size=2))
                    y,x=int(rng.integers(257-h)),int(rng.integers(257-w))
                    rgb[b,-k:,:,y:y+h,x:x+w]=0
        # Official PIL bilinear resize BEFORE conversion to [-1,1].
        resize=transforms.ResizeImages(224,224)
        current=[resize({'image':{'base_0_rgb':im[-1,0],'left_wrist_0_rgb':im[-1,1]}})['image'] for im in rgb]
        observation=api.Observation.from_dict(dict(
            image={key:np.stack([im[key] for im in current]) for key in current[0]},
            image_mask={key:np.ones(n,bool) for key in current[0]},state=states,
            tokenized_prompt=np.asarray(tokens,np.int32),tokenized_prompt_mask=np.asarray(masks,bool)))
        return observation,actions,dict(rgb=rgb,proprio=proprio),labels

    def close(self):
        self.pool.shutdown()
        for f in self.files.values(): f.close()

if __name__=='__main__':
    prepare()

"""Experiment-only interventions; current observations and native execution stay fixed."""
import hashlib
import json
from pathlib import Path
import numpy as np

MODES=('full','clear','replace_zero','tile_current','swap_one','swap_two')

def digest(a):
    a=np.asarray(a)
    return hashlib.sha256(str((a.shape,str(a.dtype))).encode()+a.tobytes()).hexdigest()

def intervene(packed, frames, buffer, mode, donor=None):
    assert mode in MODES
    out={k:np.array(v,copy=True) for k,v in packed.items()}
    assert len(frames)>=2 and frames==sorted(set(frames))
    n=len(frames); width=16; current=slice((n-1)*width,n*width)
    assert packed['static_mask'].sum()==n*width
    assert np.array_equal(packed['static_image_emb'][current],buffer[frames[-1]]['image_emb_4x4'].reshape(width,-1))
    source_ids=[]
    if mode=='clear':
        out['static_image_emb'][:(n-1)*width]=0
        out['static_mask'][:(n-1)*width]=False
    elif mode!='full':
        if mode=='tile_current':
            source_ids=[frames[-1]]*(n-1); source=buffer
        elif mode=='replace_zero':
            source_ids=[30]*(n-1); source=buffer
        else:
            assert donor is not None
            end=164 if mode=='swap_one' else 297
            source_ids=np.linspace(0,end,n).astype(int).tolist()[:-1]; source=donor
        for slot,idx in enumerate(source_ids):
            out['static_image_emb'][slot*width:(slot+1)*width]=source[idx]['image_emb_4x4'].reshape(width,-1)
    assert np.array_equal(out['static_image_emb'][current],packed['static_image_emb'][current])
    for key in ('static_pos_emb','static_state_emb'):
        assert np.array_equal(out[key],packed[key]),key
    if mode!='clear':assert np.array_equal(out['static_mask'],packed['static_mask'])
    else:
        assert out['static_mask'].sum()==width
        assert out['static_mask'][current].all()
    if mode=='full':
        assert all(np.array_equal(out[k],packed[k]) for k in packed)
    return out,source_ids

def install(policy,mode,control,log):
    assert policy.config.num_views==1 and policy.config.token_per_image==16
    assert policy.config.use_pos_emb and not policy.config.use_state_emb
    original_prepare=policy._prepare_history
    original_infer=policy.infer
    donor=None
    audit={}
    def prepare(inputs):
        nonlocal donor,audit
        cfg=json.loads(control.read_text()) if control.exists() else {}
        active=cfg.get('mode',cfg.get('visual',mode))
        clock=cfg.get('clock',None)
        assert clock in (None,164,297)
        before={k:digest(v) for k,v in inputs.items()}
        result=original_prepare(inputs)
        feats=policy.mem_buffer._history_feats
        frames=list(map(int,policy.mem_buffer.get_frame_sampling_indices(policy.step_idx,policy.config.budget,16)))
        if cfg.get('capture_donor'):
            assert policy.step_idx>=324
            donor={i:{'image_emb_4x4':np.array(feats[i]['image_emb_4x4'],copy=True)} for i in range(325)}
        packed={k:result[k] for k in ('static_image_emb','static_pos_emb','static_state_emb','static_mask')}
        changed,sources=intervene(packed,frames,feats,active,donor)
        visual_hash=digest(changed['static_image_emb'])
        source_times=frames if clock is None else np.rint(np.asarray(frames)*clock/policy.step_idx).astype(int).tolist()
        if clock is not None:
            for slot,t in enumerate(source_times):
                changed['static_pos_emb'][slot*16:(slot+1)*16]=policy.mem_buffer.pos_emb_dict['4x4'][t]
        assert digest(changed['static_image_emb'])==visual_hash
        result.update(changed)
        assert all(digest(result[k])==v for k,v in before.items())
        audit={'mode':active,'seed':int(policy._seed),'step':int(policy.step_idx),'frames':frames,'source_ids':sources,
               'valid_tokens':int(changed['static_mask'].sum()),'input_hashes':before,
               'visual':active,'clock':clock,'source_times':source_times,
               'before_hashes':{k:digest(v) for k,v in packed.items()},
               'after_hashes':{k:digest(v) for k,v in changed.items()},
               'image_feature_max_change':float(abs(changed['static_image_emb']-packed['static_image_emb']).max()),
               'current_frame_unchanged':True,'position_and_state_unchanged':clock is None}
        return result
    def infer(obs):
        result=original_infer(obs)
        assert np.isfinite(result['actions']).all()
        with log.open('a') as f:f.write(json.dumps(audit)+'\n')
        result['memory_audit']=audit
        return result
    policy._prepare_history=prepare
    policy.infer=infer

if __name__=='__main__':
    frames=list(range(31))
    buffer={i:{'image_emb_4x4':np.full((1,16,2),i,dtype=np.float32)} for i in range(325)}
    p={'static_image_emb':np.concatenate([buffer[i]['image_emb_4x4'][0] for i in frames]+[np.zeros((16,2),np.float32)]),
       'static_pos_emb':np.arange(512*3,dtype=np.float32).reshape(512,3),
       'static_state_emb':np.zeros((512,8),np.float32),'static_mask':np.arange(512)<496}
    for mode in MODES:
        o,s=intervene(p,frames,buffer,mode,buffer)
        assert o['static_image_emb'][480,0]==30
        if mode=='clear':assert not o['static_mask'][:480].any()
        if mode=='replace_zero':assert set(s)=={30}
        if mode=='swap_one':assert s==np.linspace(0,164,31).astype(int).tolist()[:-1]
        if mode=='swap_two':assert s==np.linspace(0,297,31).astype(int).tolist()[:-1]
    print('All intervention contracts passed')

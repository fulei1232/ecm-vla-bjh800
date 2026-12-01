"""Matched-query follow-up: exchange temporal coordinates without changing visual evidence."""
import json
from pathlib import Path
import numpy as np
from memory_intervention import digest,intervene

def install(policy,mode,control,log):
    assert policy.config.num_views==1 and policy.config.token_per_image==16
    assert policy.config.use_pos_emb and not policy.config.use_state_emb
    original_prepare=policy._prepare_history;original_infer=policy.infer
    audit={}
    def prepare(inputs):
        nonlocal audit
        cfg=json.loads(control.read_text()) if control.exists() else {}
        visual=cfg.get('visual','full');clock=cfg.get('clock',None)
        assert visual in ('full','tile_current') and clock in (None,164,297)
        ih={k:digest(v) for k,v in inputs.items()}
        result=original_prepare(inputs)
        frames=list(map(int,policy.mem_buffer.get_frame_sampling_indices(policy.step_idx,policy.config.budget,16)))
        packed={k:result[k] for k in ('static_image_emb','static_pos_emb','static_state_emb','static_mask')}
        changed,_=intervene(packed,frames,policy.mem_buffer._history_feats,visual)
        old_visual=digest(changed['static_image_emb'])
        source_times=frames if clock is None else np.rint(np.asarray(frames)*clock/policy.step_idx).astype(int).tolist()
        if clock is not None:
            table=policy.mem_buffer.pos_emb_dict['4x4']
            for slot,t in enumerate(source_times):changed['static_pos_emb'][slot*16:(slot+1)*16]=table[t]
        assert digest(changed['static_image_emb'])==old_visual
        assert np.array_equal(changed['static_mask'],packed['static_mask'])
        assert np.array_equal(changed['static_state_emb'],packed['static_state_emb'])
        result.update(changed);assert all(digest(result[k])==v for k,v in ih.items())
        audit={'visual':visual,'clock':clock,'seed':int(policy._seed),'step':int(policy.step_idx),'frames':frames,
               'source_times':source_times,'input_hashes':ih,'valid_tokens':int(changed['static_mask'].sum()),
               'before_hashes':{k:digest(v) for k,v in packed.items()},'after_hashes':{k:digest(v) for k,v in changed.items()}}
        return result
    def infer(obs):
        result=original_infer(obs);assert np.isfinite(result['actions']).all()
        with log.open('a') as f:f.write(json.dumps(audit)+'\n')
        result['memory_audit']=audit;return result
    policy._prepare_history=prepare;policy.infer=infer

"""Executable invariants plus real official-pi05 forward and causal action VJP tests."""
import hashlib,json,time
from pathlib import Path
import numpy as np
from flax import nnx
import jax
import jax.numpy as jnp
from openpi.models import model as api,pi0
from seq_physttt_v3_pi0 import SeqMemory,SeqPhysTTTPi0Config,ANCHOR_CHANNELS,encode_frame,pooled_rgb,SlidingWindowBuffer,full_features
from train_seq_physttt_v3 import load_parameters,causal_indices,physical_labels,ROOT

RESULTS={}
def passed(name,**details):
    RESULTS[name]={'passed':True,**details}
    print('PASS',name,json.dumps(details),flush=True)
    (ROOT/'tests.json').write_text(json.dumps(dict(status='RUNNING',tests=RESULTS),indent=2)+'\n')

def fixture(batch=2):
    state=jax.random.normal(jax.random.key(10),(batch,4,32))*.2
    state=state.at[:,:,12].set(1.).at[:,:,27:29].set(0.)
    state=state.at[:,2:,ANCHOR_CHANNELS].set(0.)
    return dict(state=state,proprio=jax.random.normal(jax.random.key(11),(batch,4,23))*.2,
        visual=jax.random.uniform(jax.random.key(12),(batch,4,96),minval=-1.,maxval=1.),
        observed=jnp.tile(jnp.array([1.,1.,0.,0.]),(batch,1)))

def small_tests():
    from phys_ttt_pi0 import PhysTTTPi0
    from types import SimpleNamespace
    m=SeqMemory(32,64,rngs=nnx.Rngs(0)); seq=fixture()
    w,read,checks,trace=m.scan(seq,gate_override=jnp.array([[jnp.nan,jnp.nan,0.,0.]]*2))
    np.testing.assert_array_equal(trace['weights'][:,1],trace['weights'][:,2])
    np.testing.assert_array_equal(trace['weights'][:,2],trace['weights'][:,3])
    frozen=m.recurrence(w,trace['keys'][:,0],trace['values'][:,0],jnp.zeros(2))
    np.testing.assert_array_equal(frozen,w)
    passed('freeze_exact',max_abs_error=float(jnp.max(jnp.abs(frozen-w))))
    np.testing.assert_allclose(jnp.linalg.norm(trace['keys'],axis=-1),1.,atol=1e-6)
    old=PhysTTTPi0._build_rel_features(None,SimpleNamespace(state=seq['state'].reshape(-1,32)))[0]
    np.testing.assert_array_equal(old,full_features(seq['state']).reshape(-1,80))
    assert m.rel_enc.kernel.shape==(80,128)
    assert m.out_prefix.kernel.shape==(192,128) and m.out_adarms.kernel.shape==(256,32)
    passed('a5_exact_80d_features_and_full_direct_bypass')
    ad,pd=m.inject(read,checks,seq['state'][:,-1])
    assert np.count_nonzero(ad)==np.count_nonzero(pd)==0
    passed('step0_zero_adarms_and_rel_prefix',adarms_max=float(jnp.max(jnp.abs(ad))),prefix_max=float(jnp.max(jnp.abs(pd))))
    graph,params=nnx.split(m,nnx.Param)
    run=jax.jit(lambda p,s:nnx.merge(graph,p).scan(s))
    buffer=SlidingWindowBuffer(L=4)
    history=[]; episode=[]; max_error=0.
    for t in range(132):
        frame=jax.tree.map(lambda x:np.asarray(x[:,t%4]),seq)
        frame['proprio']=frame['proprio']+np.float32(t*.0001)
        reset=t in (0,81)
        # Calls are separated by four physical steps, exactly as the executor.
        if reset:
            episode=[frame]
        else:
            episode.extend([frame]*4)
        indices=causal_indices(len(episode)-1, stride=4)
        expected={k:np.stack([episode[int(i)][k] for i in indices],axis=1) for k in frame}
        online=buffer.push(frame,reset=reset)
        for k in online: np.testing.assert_array_equal(online[k],expected[k])
        a,b=run(params,online),run(params,expected)
        for x,y in zip(jax.tree.leaves(a),jax.tree.leaves(b)):
            np.testing.assert_array_equal(x,y)
            max_error=max(max_error,float(jnp.max(jnp.abs(x-y))))
    passed('132_frame_sliding_window_train_online_bitwise_and_reset',max_abs_error=max_error)
    for length in (1,5,128):
        bad=jax.tree.map(lambda x:jnp.repeat(x[:,:1],length,axis=1),seq)
        try: m.scan(bad)
        except ValueError: pass
        else: raise AssertionError('Non-four-frame scan was accepted')
    stats=json.loads((ROOT/'train/assets/geo_stats.json').read_text())
    raw=np.array([.1,.2,-.3,.4,.1,.2,.3,.8]); norm=raw.copy()
    a={'center_m':[.1,-.2,.8],'radius_m':.03,'neighbors':[]}
    b={'center_m':None,'radius_m':None,'neighbors':[]}
    _,p1=encode_frame(norm,raw,raw,a,'S',stats); _,p2=encode_frame(norm,raw,raw,b,'S',stats)
    np.testing.assert_array_equal(p1,p2)
    np.testing.assert_array_equal(causal_indices(1),[0,0,0,1])
    np.testing.assert_array_equal(causal_indices(20,stride=4),[8,12,16,20])
    np.testing.assert_array_equal(causal_indices(5,stride=4),[0,0,1,5])
    passed('proprio_anchor_independence_and_fixed_length_causality')
    # A valid nonzero direct path even with W0=0 and every write frozen.
    m.w0.value=jnp.zeros_like(m.w0.value)
    m.out_adarms.kernel.value=jax.random.normal(jax.random.key(40),m.out_adarms.kernel.shape)*.01
    m.out_prefix.kernel.value=jax.random.normal(jax.random.key(41),m.out_prefix.kernel.shape)*.01
    def bypass(state):
        changed={**seq,'state':state}
        _,read,checks,_=m.scan(changed,gate_override=jnp.zeros((2,4)))
        assert read.shape==(2,64)
        ad,pd=m.inject(read,checks,state[:,-1])
        return jnp.sum(ad**2)+jnp.sum(pd**2)
    dg=jax.grad(bypass)(seq['state'])[:,-1,13:19]
    assert np.linalg.norm(dg)>0
    passed('direct_geometry_survives_zero_memory',gradient_norm=float(jnp.linalg.norm(dg)))
    # Time just four 64x64 writes, batch=1, including synchronized JIT dispatch.
    keys=trace['keys'][:1].swapaxes(0,1); values=trace['values'][:1].swapaxes(0,1)
    def four(w,k,v):
        return jax.lax.scan(lambda carry,kv:(m.recurrence(carry,*kv,jnp.ones(1)),None),w,(k,v))[0]
    timed=jax.jit(four); w0=m.prior(1)
    for _ in range(20): timed(w0,keys,values).block_until_ready()
    timings=[]
    for _ in range(200):
        t=time.perf_counter_ns(); timed(w0,keys,values).block_until_ready()
        timings.append((time.perf_counter_ns()-t)/1e6)
    median=float(np.median(timings))
    assert median<.1,median
    passed('four_64x64_update_latency',median_ms=median,p95_ms=float(np.percentile(timings,95)),batch_size=1)
    jax.clear_caches()


def safe_label_test():
    from train_seq_physttt_v3 import rm75_fk
    prepared=ROOT.parent/'memharvest_v33_dagger_ft20k_20261126/prepared'
    records=json.loads((prepared/'validated.json').read_text())['records']
    anchors=json.loads((ROOT/'physttt_anchors.json').read_text())
    from types import SimpleNamespace
    from train_physttt_rel_pi05 import Batches as A5Batches, MIX
    groups={}
    for kind in MIX:
        ids=np.array([i for i,r in enumerate(records) if r['sampling_group']==kind])
        groups[kind]=(ids,np.cumsum([records[i]['frames'] for i in ids]))
    sampler=SimpleNamespace(groups=groups)
    pairs=[pair for step in range(8) for pair in A5Batches.sample_pairs(sampler,step,32,20261129)][:500]
    rows=[]; motion_cache={}; vis_rows=[]
    for index,frame in pairs:
        record=records[index]; info=anchors[record['episode']]
        if index not in motion_cache:
            motion_cache[index]=np.load(prepared/(record['episode']+'.motion.npy'),mmap_mode='r')
        raw=motion_cache[index][frame,0]
        pick=record['kind']=='S' and info['center_m'] is not None
        safe,dist=physical_labels(raw,info) if pick else (0.,0.)
        old=0.
        if pick:
            tcp,_=rm75_fk(raw[:7])
            margin=min((np.linalg.norm(tcp-np.asarray(c))-float(radius)-.035 for c,radius in info.get('neighbors',[])),default=.30)
            expected=float(dist<=float(info['radius_m'])+.065 and margin>.015)
            old=float(dist<=float(info['radius_m'])+.015 and margin>.010)
            assert safe==expected
        if pick:
            from train_seq_physttt_v3 import visibility_label
            for t in causal_indices(int(frame)):
                _, dt=physical_labels(motion_cache[index][t,0],info)
                y=visibility_label(dt,True)
                np.testing.assert_allclose(y,1./(1.+np.exp(-(dt-.085)/.020)),rtol=1e-10)
                vis_rows.append((dt,y))
        rows.append((safe,old,float(pick)))
    rows=np.asarray(rows)
    positive,old_positive,pick_count=map(int,rows.sum(axis=0))
    assert len(rows)==500 and .01<positive/500<.9,(positive,pick_count)
    assert positive>old_positive
    vr=np.asarray(vis_rows); near=vr[:,0]<.085; far=vr[:,0]>.125
    assert near.any() and far.any() and (vr[near,1]<.5).all() and (vr[far,1]>.88).all()
    assert np.ptp(vr[:,1])>.5
    passed('y_vis_soft_real_pick_windows',samples=len(vr),mean=float(vr[:,1].mean()),
           min=float(vr[:,1].min()),max=float(vr[:,1].max()),near_count=int(near.sum()),
           near_mean=float(vr[near,1].mean()),far_count=int(far.sum()),far_mean=float(vr[far,1].mean()))
    # Exact envelope and strict clearance boundaries in physical coordinates.
    raw=np.zeros(8); tcp,_=rm75_fk(raw[:7])
    info=dict(center_m=(tcp+np.array([.09,0,0])).tolist(),radius_m=.03,neighbors=[])
    assert physical_labels(raw,info)[0]==1.
    info['center_m']=(tcp+np.array([.10,0,0])).tolist()
    assert physical_labels(raw,info)[0]==0.
    info['center_m']=(tcp+np.array([.09,0,0])).tolist()
    info['neighbors']=[((tcp+np.array([0,.07,0])).tolist(),.03)]
    assert physical_labels(raw,info)[0]==0.
    passed('safe_close_first500_real_frames',samples=500,positive=positive,positive_rate=positive/500,
           pick_samples=pick_count,pick_positive_rate=positive/max(1,pick_count),old_15mm_positive=old_positive,
           old_15mm_rate=old_positive/500,order='first 500 training sampler examples, seed=20261129, steps=0..7',
           raw_manifest_first500_note='All first 500 chronological manifest frames are R (reset), so safe supervision is masked there',
           envelope_m=.065,neighbor_clearance_m=.015)


def anti_shortcut_test():
    m=SeqMemory(32,64,rngs=nnx.Rngs(77)); seq=fixture()
    baseline=m.scan(seq)[2]
    max_logit=max_gamma=0.
    channels=np.r_[ANCHOR_CHANNELS,27:29]
    for seed in range(16):
        tamper=jax.random.normal(jax.random.key(seed),(2,4,len(channels)))*100.
        if seed==0: tamper=jnp.zeros_like(tamper)
        changed={**seq,'state':seq['state'].at[:,:,channels].set(tamper),
                 'observed':jnp.ones_like(seq['observed']) if seed%2 else jnp.zeros_like(seq['observed'])}
        actual=m.scan(changed)[2]
        for key in ('vis_logits','gamma_vis'):
            np.testing.assert_array_equal(actual[key],baseline[key])
        max_logit=max(max_logit,float(jnp.max(jnp.abs(actual['vis_logits']-baseline['vis_logits']))))
        max_gamma=max(max_gamma,float(jnp.max(jnp.abs(actual['gamma_vis']-baseline['gamma_vis']))))
    dg=jax.grad(lambda st:jnp.sum(m.scan({**seq,'state':st})[2]['gamma_vis']))(seq['state'])
    assert np.count_nonzero(dg)==0 and max_logit==max_gamma==0.
    assert m.write_hidden.kernel.shape==(23+64,64)
    assert (np.asarray(baseline['gamma_vis'])>0).all(), 'observed must not mask neural gamma'
    passed('anti_shortcut_exact_state_and_observed_independence',vis_logits_max_abs_error=max_logit,
           gamma_vis_max_abs_error=max_gamma,state_jacobian_max_abs_error=float(jnp.max(jnp.abs(dg))))


def a5_encoding_test():
    from phys_ttt_pi0 import encode_physttt_state
    stats=json.loads((ROOT/'train/assets/geo_stats.json').read_text())
    rng=np.random.default_rng(177); maximum=0.
    for i in range(300):
        raw=rng.normal(0,.3,8); prev=raw+rng.normal(0,.01,8); norm=rng.normal(0,.5,8)
        kind='R' if i%3==0 else 'S'
        info=dict(center_m=None if i%5==0 else [.1,-.2,.8],radius_m=.03,
                  neighbors=[([.2,-.1,.7],.025)])
        actual,prop=encode_frame(norm,raw,prev,info,kind,stats)
        expected=encode_physttt_state(norm,raw,prev,info['center_m'],info['radius_m'],info['neighbors'],kind,stats)
        np.testing.assert_array_equal(actual,expected)
        maximum=max(maximum,float(np.max(np.abs(actual-expected))))
        if kind=='R' or info['center_m'] is None: assert np.count_nonzero(actual[20:23])==0
    assert maximum==0.
    passed('a5_32_channels_bitwise_unchanged',samples=300,max_abs_diff=maximum)


def augmentation_test():
    from types import SimpleNamespace
    from unittest.mock import patch
    from seq_physttt_v3_pi0 import SeqPhysTTTPi0
    seq=fixture(1)
    yy,xx=np.mgrid[:256,:256]
    rgb=np.stack([xx/127.5-1,yy/127.5-1,np.sin(xx/13)],-1).astype(np.float32)[None]
    rgb[:,64:192,40:160]=-1.
    obs=api.Observation(images={'base_0_rgb':jnp.asarray(rgb),'left_wrist_0_rgb':jnp.asarray(rgb[:,::-1].copy())},
        image_masks={'base_0_rgb':jnp.ones(1,bool),'left_wrist_0_rgb':jnp.ones(1,bool)},state=seq['state'][:,-1])
    labels=dict(vis=jnp.array([[1.,.8,0.,0.]]),safe=jnp.ones(1),phase=jnp.zeros(1),dist=jnp.ones(1)*.1,pick=jnp.ones(1))
    captured=[]; modes=[]; original=api.preprocess_observation
    def preprocess(rng,observation,*,train=False):
        result=original(rng,observation,train=train)
        modes.append(train); return result
    def flow(observation,x,time,ad,pd):
        captured.append(observation); return jnp.zeros_like(x)
    probe=SimpleNamespace(seq=SeqMemory(32,64,rngs=nnx.Rngs(10)),flow=flow,action_dim=32,action_horizon=20,
                          gripper_weight=2.,horizon_decay=.12,velocity_weight=.15)
    with patch.object(api,'preprocess_observation',side_effect=preprocess):
        for train,seed in [(True,1),(True,2),(False,1),(False,2)]:
            total,metrics=SeqPhysTTTPi0.compute_loss(probe,jax.random.key(seed),obs,jnp.zeros((1,20,32)),
                sequence=seq,labels=labels,train=train,return_metrics=True)
            expected=metrics['loss_ph_fm']+.02*metrics['loss_vis']+.02*metrics['loss_safe']+.015*metrics['loss_phase']+.02*metrics['loss_dist']
            np.testing.assert_array_equal(total,expected)
    assert modes==[True,True,False,False]
    differences={}
    for key in obs.images:
        train_delta=float(jnp.max(jnp.abs(captured[0].images[key]-captured[1].images[key])))
        eval_delta=float(jnp.max(jnp.abs(captured[2].images[key]-captured[3].images[key])))
        assert train_delta>1e-3 and eval_delta==0.
        differences[key]=dict(train_rng_max_diff=train_delta,eval_rng_max_diff=eval_delta)
    passed('compute_loss_standard_openpi_augmentation_and_aux_weights',**differences)


def jitter_test():
    from train_seq_physttt_v3 import window_anchor_info
    info=dict(center_m=[.1,-.2,.8],radius_m=.03,neighbors=[])
    before=json.dumps(info); rng=np.random.default_rng(91)
    draws=[window_anchor_info(info,rng) for _ in range(20000)]
    shifts=np.array([d['center_m'] for d in draws])-info['center_m']
    radii=np.array([d['radius_m'] for d in draws])-.03
    sigma=shifts.std(0)
    assert np.all((sigma>.0048)&(sigma<.0052)) and .0019<radii.std()<.0021
    assert abs(shifts.mean())<.0001 and abs(radii.mean())<.0001 and json.dumps(info)==before
    passed('window_jitter_gaussian_5mm_2mm',samples=len(draws),center_std_mm=(sigma*1000).tolist(),radius_std_mm=float(radii.std()*1000))


def sampling_test():
    from train_seq_physttt_v3 import Batches,visibility_label
    prepared=Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_dagger_ft20k_20261126/prepared')
    records=json.loads((prepared/'validated.json').read_text())['records']
    subset=[next(r for r in records if r['sampling_group']==group and r['frames']>20) for group in ('S','D','R')]
    info=json.loads((ROOT/'physttt_anchors.json').read_text()); stats=json.loads((ROOT/'train/assets/geo_stats.json').read_text())
    data=Batches(prepared,subset,info,stats); data.sample_pairs=lambda *args:[(0,20)]*4
    seen=set(); offsets=[]; occluded=0; all_y=[]; max_shared=0.
    clean=data.batch(0,4,42,augment=False)
    for step in range(60):
        obs,actions,valid,seq,labels=data.batch(step,4,42)
        for i in range(4):
            k=int(labels['cutout'][0,i].sum()); seen.add(k); occluded+=int(k>0)
            assert k in (0,1,2)
            np.testing.assert_array_equal(seq['proprio'][0,i],clean[3]['proprio'][0,i])
            for name in ('safe','phase','dist'):
                np.testing.assert_array_equal(labels[name][0,i],clean[4][name][0,i])
            unhidden=4-k
            shifts=(seq['state'][0,i,:unhidden,8:11]-clean[3]['state'][0,i,:unhidden,8:11])*np.array(stats['center_std'])
            shared=float(np.max(np.abs(shifts-shifts[:1]))); max_shared=max(max_shared,shared)
            assert shared==0., shared
            np.testing.assert_array_equal(seq['state'][0,i,:unhidden,11],np.repeat(seq['state'][0,i,0,11],unhidden))
            offsets.append(shifts[0])
            for ell,t in enumerate(causal_indices(20)):
                _,dist=physical_labels(data.motion[0][t,0],info[subset[0]['episode']])
                expected=visibility_label(dist,True,bool(labels['cutout'][0,i,ell]))
                np.testing.assert_allclose(labels['vis'][0,i,ell],expected,atol=3e-8)
            if k:
                assert np.count_nonzero(seq['state'][0,i,-k:][:,ANCHOR_CHANNELS])==0
                assert np.count_nonzero(seq['state'][0,i,-k:,27:29])==0
                assert np.count_nonzero(labels['vis'][0,i,-k:])==0
                assert (seq['observed'][0,i,:-k]==1).all()
                black=np.all(obs.images['base_0_rgb'][0,i]==-1,axis=-1)
                assert black.sum()>=64*64
                np.testing.assert_array_equal(obs.images['left_wrist_0_rgb'][0,i],clean[0].images['left_wrist_0_rgb'][0,i])
            all_y.extend(labels['vis'][0,i].tolist())
    repeated=data.batch(0,4,42)
    first=data.batch(0,4,42)
    for a,b in zip(jax.tree.leaves(repeated),jax.tree.leaves(first)): np.testing.assert_array_equal(a,b)
    data.frame_workers.shutdown()
    offsets=np.asarray(offsets)
    assert seen=={0,1,2} and np.unique(offsets,axis=0).shape[0]==len(offsets)
    assert np.all((offsets.std(0)>.0038)&(offsets.std(0)<.0062))
    assert .20<occluded/240<.40
    passed('real_sampler_shared_jitter_independent_batch_step_tail_occlusion',windows=240,tail_lengths=sorted(seen),
           shared_offset_max_error_m=max_shared,center_std_mm=(offsets.std(0)*1000).tolist(),
           cutout_window_rate=occluded/240,y_vis_mean=float(np.mean(all_y)),y_vis_zero_rate=float(np.mean(np.array(all_y)==0)))


def integration_tests():
    cfg=SeqPhysTTTPi0Config(action_horizon=20,max_token_len=64)
    graph,params,_=load_parameters(Path('/media/fulei/fuleivla/ecm_vla/cache/memharvest_v33/weights/pi05_base'),cfg,jax.random.key(20261128))
    # Real prepared RGB with a physical black block in current fixed-camera image.
    prepared=Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_dagger_ft20k_20261126/prepared')
    record=next(r for r in json.loads((prepared/'validated.json').read_text())['records'] if r['kind']=='S')
    rgb=np.asarray(np.load(prepared/(record['episode']+'.rgb.npy'),mmap_mode='r')[3],np.float32)/127.5-1.
    rgb[0,64:192,64:192]=-1.
    seq=fixture(1); seq['visual']=seq['visual'].at[:,-1].set(pooled_rgb(rgb)[None])
    obs=api.Observation(images={'base_0_rgb':jnp.asarray(rgb[None,0]),'left_wrist_0_rgb':jnp.asarray(rgb[None,1])},
        image_masks={'base_0_rgb':jnp.ones(1,bool),'left_wrist_0_rgb':jnp.ones(1,bool)},state=seq['state'][:,-1],
        tokenized_prompt=jnp.ones((1,64),jnp.int32),tokenized_prompt_mask=jnp.ones((1,64),bool))
    obs=api.preprocess_observation(None,obs,train=False)
    x=jax.random.normal(jax.random.key(20),(1,20,32)); t=jnp.array([.3])
    def forward(p,enabled):
        model=nnx.merge(graph,p)
        if enabled:
            _,m,c,_=model.seq.scan(seq)
            ad,pd=model.seq.inject(m,c,seq['state'][:,-1])
            return model.flow(obs,x,t,ad,pd)
        prefix,pm,pa=pi0.Pi0.embed_prefix(model,obs)
        prefix=jnp.concatenate([prefix,jnp.zeros((1,2,prefix.shape[-1]),prefix.dtype)],1)
        pm=jnp.concatenate([pm,jnp.ones((1,2),bool)],1)
        pa=jnp.concatenate([pa,jnp.array([False,False])])
        suffix,sm,sa,cond=pi0.Pi0.embed_suffix(model,obs,x,t)
        mask=jnp.concatenate([pm,sm],1); ar=jnp.concatenate([pa,sa])
        (_,out),_=model.PaliGemma.llm([prefix,suffix],mask=pi0.make_attn_mask(mask,ar),positions=jnp.cumsum(mask,1)-1,adarms_cond=[None,cond])
        return model.action_out_proj(out[:,-20:])
    def prefix_assertions(p):
        model=nnx.merge(graph,p)
        base,mask,ar=pi0.Pi0.embed_prefix(model,obs)
        _,m,c,_=model.seq.scan(seq)
        ad,pd=model.seq.inject(m,c,seq['state'][:,-1])
        actual,am,aa=model.conditioned_prefix(obs,pd)
        return base,mask,ar,actual,am,aa,ad,pd
    b,bm,ba,a,am,aa,ad,pd=jax.jit(prefix_assertions)(params)
    assert a.shape[1]==b.shape[1]+2 and am.shape[1]==bm.shape[1]+2 and aa.shape[0]==ba.shape[0]+2
    np.testing.assert_array_equal(a[:,:b.shape[1]],b)
    np.testing.assert_array_equal(am[:,:bm.shape[1]],bm)
    assert np.asarray(am[:,-2:]).all() and not np.asarray(aa[-2:]).any()
    assert np.count_nonzero(ad)==np.count_nonzero(pd)==0
    passed('real_prefix_appends_two_preserves_every_original_patch',base_length=b.shape[1],v3_length=a.shape[1])
    compiled=jax.jit(forward,static_argnums=1)
    base=compiled(params,False); actual=compiled(params,True)
    np.testing.assert_array_equal(actual,base)
    passed('official_pi05_a5_appended_zero_prefix_step0_bitwise_flow',max_abs_error=float(jnp.max(jnp.abs(actual-base))),parameters=sum(v.size for v in jax.tree.leaves(params)))
    # Nonzero readout represents the first learned step. At exact zero initialization
    # action->memory gradients are mathematically zero; no straight-through trick.
    model=nnx.merge(graph,params)
    model.seq.out_adarms.kernel.value=jax.random.normal(jax.random.key(21),model.seq.out_adarms.kernel.shape)*.01
    model.seq.out_prefix.kernel.value=jax.random.normal(jax.random.key(22),model.seq.out_prefix.kernel.shape)*.01
    graph,params=nnx.split(model,nnx.Param)
    override=jnp.array([[jnp.nan,jnp.nan,0.,0.]])
    _,memory,_,_=model.seq.scan(seq,gate_override=override)
    def action_loss(p,m):
        net=nnx.merge(graph,p)
        c=net.seq.check(m,seq['proprio'][:,-1],seq['visual'][:,-1],seq['state'][:,-1])
        ad,pd=net.seq.inject(m,c,seq['state'][:,-1])
        pred=net.flow(obs,x,t,ad,pd)[...,:8]
        # The physical weighted flow-matching objective, no auxiliary loss.
        dw=jnp.array([1.,1.,1.,1.,1.,1.,1.,2.]); dw/=dw.mean()
        hw=jnp.exp(-.12*jnp.arange(20)); hw/=hw.mean()
        err=pred-x[...,:8]
        ph=jnp.mean(err**2*dw,-1)
        vel=jnp.pad(jnp.mean((err[:,1:]-err[:,:-1])**2*dw,-1),((0,0),(0,1)))
        return jnp.mean((ph+.15*vel)*hw)
    loss,dm=jax.jit(jax.value_and_grad(action_loss,argnums=1))(params,memory)
    assert np.isfinite(loss) and np.isfinite(dm).all() and np.linalg.norm(dm)>0
    ag,ap=nnx.split(model.seq,nnx.Param)
    # Untie only for the derivative measurement, so each history step gets an
    # independently measured projection/gate gradient from the SAME action loss.
    def causal_pullback(p0,p1):
        modules=[nnx.merge(ag,p0),nnx.merge(ag,p1),model.seq,model.seq]
        w=modules[0].prior(1)
        for ell,mod in enumerate(modules):
            inp=(seq['state'][:,ell],seq['proprio'][:,ell],seq['visual'][:,ell],seq['observed'][:,ell],override[:,ell])
            w,trace=mod.cell(w,inp)
        return jnp.sum(trace[0]*jax.lax.stop_gradient(dm))
    grads=jax.grad(causal_pullback,argnums=(0,1))(ap,ap)
    norms={}
    for ell,g in enumerate(grads):
        for name in ('pk','pv','write_gate','write_hidden'):
            norm=float(jnp.sqrt(sum(jnp.sum(v*v) for v in jax.tree.leaves(g[name]))))
            assert np.isfinite(norm) and norm>0,(ell,name,norm)
            norms[f'frame{ell}_{name}']=norm
    passed('real_ph_fm_causal_meta_gradients_last2_frozen',action_loss=float(loss),**norms)

if __name__=='__main__':
    started=time.monotonic()
    try:
        anti_shortcut_test(); a5_encoding_test(); augmentation_test(); jitter_test(); small_tests(); safe_label_test(); sampling_test(); integration_tests()
    except BaseException as exc:
        (ROOT/'tests.json').write_text(json.dumps(dict(status='FAILED',error=repr(exc),tests=RESULTS),indent=2)+'\n')
        raise
    (ROOT/'tests.json').write_text(json.dumps(dict(status='ALL_PASSED',tests=RESULTS,elapsed_s=time.monotonic()-started,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'source').glob('*')) if p.is_file()}),indent=2)+'\n')
    print('ALL TESTS PASSED',flush=True)

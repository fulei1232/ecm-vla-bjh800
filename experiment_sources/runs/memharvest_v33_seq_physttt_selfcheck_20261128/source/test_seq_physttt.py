"""Executable invariants plus real official-pi05 forward and causal action VJP tests."""
import json,time
from pathlib import Path
import numpy as np
from flax import nnx
import jax
import jax.numpy as jnp
from openpi.models import model as api,pi0
from seq_physttt_pi0 import SeqMemory,SeqPhysTTTPi0Config,ANCHOR_CHANNELS,encode_frame,pooled_rgb
from train_seq_physttt import load_parameters,causal_indices,physical_labels,ROOT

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
    m=SeqMemory(32,64,rngs=nnx.Rngs(0)); seq=fixture()
    override=jnp.tile(jnp.array([jnp.nan,jnp.nan,0.,0.]),(2,1))
    w,read,checks,trace=m.scan(seq,gate_override=override)
    frozen=m.recurrence(w,trace['keys'][:,0],trace['values'][:,0],jnp.zeros(2))
    np.testing.assert_array_equal(frozen,w)
    passed('freeze_exact',max_abs_error=float(jnp.max(jnp.abs(frozen-w))))
    online=None
    for t in range(4):
        online,rm,cm,_=m.online_step(jax.tree.map(lambda x:x[:,t],seq),online,gate_override=override[:,t])
    np.testing.assert_array_equal(online,w); np.testing.assert_array_equal(rm,read)
    passed('online_scan_bitwise',max_abs_error=float(jnp.max(jnp.abs(online-w))))
    reset=m.reset_memory(2,w,jnp.array([True,False]))
    np.testing.assert_array_equal(reset[0],m.w0.value); np.testing.assert_array_equal(reset[1],w[1])
    ad,pd=m.inject(read,checks)
    assert np.count_nonzero(ad)==np.count_nonzero(pd)==0
    for key in ('gamma_vis','p_safe_close','p_phase'):
        assert np.isfinite(checks[key]).all() and (np.asarray(checks[key])>=0).all() and (np.asarray(checks[key])<=1).all()
    assert np.isfinite(checks['d_pred']).all() and (np.asarray(checks['d_pred'])>0).all()
    passed('zero_injection_selfcheck_and_reset',shapes={k:list(checks[k].shape) for k in ('gamma_vis','p_safe_close','p_phase','d_pred')})
    # Query features are independent of ANY target anchor, including missing anchors.
    stats=json.loads((ROOT/'train/assets/geo_stats.json').read_text())
    raw=np.array([.1,.2,-.3,.4,.1,.2,.3,.8]); norm=raw.copy()
    a={'center_m':[.1,-.2,.8],'radius_m':.03,'neighbors':[]}
    b={'center_m':None,'radius_m':None,'neighbors':[]}
    _,p1=encode_frame(norm,raw,raw,a,'S',stats); _,p2=encode_frame(norm,raw,raw,b,'S',stats)
    np.testing.assert_array_equal(p1,p2)
    np.testing.assert_array_equal(causal_indices(1),[0,0,0,1])
    np.testing.assert_array_equal(causal_indices(10),[7,8,9,10])
    passed('proprio_anchor_independence_and_causality')
    # Stable long visible/occluded rollout and future-prefix independence.
    short=jax.tree.map(lambda x:x[:,:2],seq)
    _,_,_,a=m.scan(short)
    _,_,_,b=m.scan(seq)
    np.testing.assert_array_equal(a['memory'],b['memory'][:,:2])
    long=jax.tree.map(lambda x:jnp.tile(x,(1,256,*([1]*(x.ndim-2)))),seq)
    wl,_,_,_=m.scan(long)
    assert np.isfinite(wl).all()
    passed('causal_prefix_and_1024_frame_stability',max_abs_weight=float(jnp.max(jnp.abs(wl))))
    jax.clear_caches()


def sampling_test():
    from concurrent.futures import ThreadPoolExecutor
    from openpi.models.tokenizer import PaligemmaTokenizer
    from train_seq_physttt import Batches
    prepared=Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_dagger_ft20k_20261126/prepared')
    records=json.loads((prepared/'validated.json').read_text())['records']
    subset=[next(r for r in records if r['sampling_group']==group and r['frames']>20) for group in ('S','D','R')]
    record=subset[0]
    data=Batches(prepared,subset,json.loads((ROOT/'physttt_anchors.json').read_text()),json.loads((ROOT/'train/assets/geo_stats.json').read_text()))
    data.sample_pairs=lambda *args:[(0,10)]*4
    seen=set()
    clean=data.batch(0,4,42,augment=False)
    for step in range(20):
        obs,actions,valid,seq,labels=data.batch(step,4,42)
        for i in range(4):
            k=int((labels['vis'][0,i]==0).sum()); seen.add(k)
            assert k in (0,1,2)
            np.testing.assert_array_equal(seq['proprio'][0,i],clean[3]['proprio'][0,i])
            for name in ('safe','phase','dist'):
                np.testing.assert_array_equal(labels[name][0,i],clean[4][name][0,i])
            if k:
                assert np.count_nonzero(seq['state'][0,i,-k:][:,ANCHOR_CHANNELS])==0
                assert (labels['vis'][0,i,:-k]==1).all()
                black=np.all(obs.images['base_0_rgb'][0,i]==-1,axis=-1)
                assert black.sum()>=64*64
                np.testing.assert_array_equal(obs.images['left_wrist_0_rgb'][0,i],clean[0].images['left_wrist_0_rgb'][0,i])
        if seen=={0,1,2}:
            break
    data.frame_workers.shutdown()
    assert seen=={0,1,2}
    passed('real_sampler_tail1_tail2_blackout_and_label_integrity',tested_tail_lengths=sorted(seen))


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
            ad,pd=model.seq.inject(m,c)
            return model.flow(obs,x,t,ad,pd)
        prefix,pm,pa=pi0.Pi0.embed_prefix(model,obs)
        suffix,sm,sa,cond=pi0.Pi0.embed_suffix(model,obs,x,t)
        mask=jnp.concatenate([pm,sm],1); ar=jnp.concatenate([pa,sa])
        (_,out),_=model.PaliGemma.llm([prefix,suffix],mask=pi0.make_attn_mask(mask,ar),positions=jnp.cumsum(mask,1)-1,adarms_cond=[None,cond])
        return model.action_out_proj(out[:,-20:])
    compiled=jax.jit(forward,static_argnums=1)
    base=compiled(params,False); actual=compiled(params,True)
    np.testing.assert_array_equal(actual,base)
    passed('official_pi05_step0_bitwise_flow',max_abs_error=float(jnp.max(jnp.abs(actual-base))),parameters=sum(v.size for v in jax.tree.leaves(params)))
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
        c=net.seq.check(m,seq['proprio'][:,-1],seq['visual'][:,-1])
        ad,pd=net.seq.inject(m,c)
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
        w=modules[0].reset_memory(1)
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
        small_tests(); sampling_test(); integration_tests()
    except BaseException as exc:
        (ROOT/'tests.json').write_text(json.dumps(dict(status='FAILED',error=repr(exc),tests=RESULTS),indent=2)+'\n')
        raise
    (ROOT/'tests.json').write_text(json.dumps(dict(status='ALL_PASSED',tests=RESULTS,elapsed_s=time.monotonic()-started),indent=2)+'\n')
    print('ALL TESTS PASSED',flush=True)

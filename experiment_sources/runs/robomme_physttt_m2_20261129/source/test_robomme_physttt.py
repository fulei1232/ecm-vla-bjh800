"""Executable M2 acceptance tests, including real pi05_base FM meta-gradients."""
import ast,dataclasses,gc,json,time
from pathlib import Path
import h5py
import numpy as np
from flax import nnx
import jax
import jax.numpy as jnp
import optax
from openpi import transforms
from openpi.models import pi0,model as api
from openpi.shared import normalize as official_norm
from robomme_data import ROOT,DATA,TASKS,RoboMMEBatches,causal_indices,normalize,atomic_json
from robomme_physttt_pi0 import SeqMemory,GeneralSeqPhysTTTConfig,pooled_rgb,recurrence,scan_writes,unit

report={}
def passed(name,details=True):
    report[name]=details
    print('PASS '+name+' '+json.dumps(details),flush=True)

def test_data():
    audit=json.loads((ROOT/'audit/dataset.json').read_text())
    assert set(audit['counts'])==set(TASKS)
    assert len({(r['task'],r['episode']) for r in audit['records']})==len(audit['records'])
    total=0
    for r in audit['records']:
        m=dict(np.load(r['motion']))
        assert m['state'].shape==m['action'].shape==(r['length'],8)
        assert np.array_equal(m['is_demo'],np.arange(r['length'])<r['exec_start'])
        for t in range(r['length']):
            idx=causal_indices(t)
            expected=np.r_[np.floor(np.linspace(0,max(0,t-4),4)).astype(int),np.maximum(0,np.arange(t-3,t+1))]
            assert np.array_equal(idx,expected) and idx.shape==(8,)
            assert (idx>=0).all() and (idx<=t).all() and idx[-1]==t
            if t>=r['exec_start']:
                tail=np.minimum(t+np.arange(20),r['length']-1)
                assert tail.min()>=r['exec_start'] and tail.max()<r['length']
                total+=1
    assert total==sum(c['execution_samples'] for c in audit['counts'].values())
    ds=RoboMMEBatches(workers=2)
    pairs=[]
    for task in TASKS:
        i=next(i for i,r in enumerate(ds.records) if r['task']==task)
        pairs.append((i,ds.records[i]['exec_start']))
    batch=ds.batch(0,6,20261129,p_occ=0,pairs=pairs)
    obs,actions,seq,labels=batch
    assert seq['rgb'].shape==(6,8,2,256,256,3) and seq['proprio'].shape==(6,8,17)
    assert obs.state.shape==(6,32) and actions.shape==(6,20,32)
    assert all(x.shape==(6,224,224,3) for x in obs.images.values())
    assert np.all(actions[:,:,8:]==0) and np.all(obs.state[:,8:]==0)
    # Execute only the official tokenizer class, without importing unrelated memory models.
    import logging,sentencepiece
    from openpi.shared import download
    source=Path('/media/fulei/fuleivla/acm_vla/vendor/robomme_policy_learning/src/mme_vla_suite/training/config.py').read_text()
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='PaligemmaTokenizer')
    scope=dict(np=np,logging=logging,sentencepiece=sentencepiece,download=download)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<official tokenizer>','exec'),scope)
    official_encoder=scope['PaligemmaTokenizer'](200)
    for i,_ in pairs:
        expected=official_encoder.tokenize(ds.records[i]['prompt'],state=None)
        assert all(np.array_equal(x,y) for x,y in zip(expected,ds.prompts[i]))
    passed('official_RoboMME_prompt_token_equality')
    stats=official_norm.load(DATA/'meta')
    transform=transforms.Normalize(stats,use_quantiles=True)
    for b,(i,t) in enumerate(pairs):
        r=ds.records[i]; motion=ds.motion[i]
        with h5py.File(r['h5'],'r') as f:
            ep=f[r['episode']]
            raw=np.stack([ep[f'timestep_{min(t+h,r["length"]-1)}/action/joint_action'][()] for h in range(20)]).astype(np.float32)
            assert np.array_equal(raw,motion['action'][np.minimum(t+np.arange(20),r['length']-1)])
            raw_state=np.r_[ep[f'timestep_{t}/obs/joint_state'][()],ep[f'timestep_{t}/obs/gripper_state'][()][:1]]
        data=transforms.DeltaActions(transforms.make_bool_mask(7,-1))({'state':raw_state.copy(),'actions':raw.copy()})
        expected=transform(data)
        np.testing.assert_allclose(actions[b,:,:8],expected['actions'],atol=2e-6)
        np.testing.assert_allclose(obs.state[b,:8],expected['state'],atol=2e-6)
        recovered=transforms.Unnormalize(stats,use_quantiles=True)({'actions':actions[b,:,:8].copy(),'state':obs.state[b,:8].copy()})
        recovered=transforms.AbsoluteActions(transforms.make_bool_mask(7,-1))({**recovered,'state':raw_state})
        np.testing.assert_allclose(recovered['actions'],raw,atol=5e-6)
    a=ds.batch(10,6,20261129,p_occ=1.,pairs=pairs)
    b=ds.batch(10,6,20261129,p_occ=1.,pairs=pairs)
    assert all(np.array_equal(x,y) for x,y in zip(jax.tree.leaves(a),jax.tree.leaves(b)))
    assert np.all(a[3][:,:6]==1) and np.all(a[3][:,-1]==0)
    assert np.all((a[3]==0).sum(1)>=1) and np.all((a[3]==0).sum(1)<=2)
    for row in range(6):
        assert np.mean(a[2]['rgb'][row,-1]==0)>.35
    passed('all_six_HDF5_protocol_causal_boundaries',dict(episodes=len(ds.records),execution_samples=total,counts=audit['counts']))
    passed('normalization_action_alignment_and_deterministic_occlusion')
    return ds,batch

def test_memory():
    memory=SeqMemory(1024,2048,rngs=nnx.Rngs(20261129))
    sequence=dict(rgb=jnp.asarray(np.random.default_rng(1).integers(0,256,(2,8,2,32,32,3),dtype=np.uint8)),
                  proprio=jax.random.normal(jax.random.key(2),(2,8,17))*.1)
    other=SeqMemory(1024,2048,rngs=nnx.Rngs(20261129),disable_vis_gate=True)
    for x,y in zip(jax.tree.leaves(nnx.state(memory,nnx.Param)),jax.tree.leaves(nnx.state(other,nnx.Param))):
        np.testing.assert_array_equal(x,y)
    passed('same_seed_identical_parameter_initialization')
    del other
    ad,prefix,trace=memory.scan(sequence)
    assert np.max(np.abs(ad))==0 and np.max(np.abs(prefix))==0
    assert prefix.shape==(2,2,2048)
    prior=jnp.broadcast_to(memory.w0.value,(2,64,64))
    _,_,frozen=memory.scan(sequence,gate_override=jnp.zeros((2,8)))
    error=float(jnp.max(jnp.abs(frozen['weights']-prior[:,None])))
    assert error<1e-6
    assert np.array_equal(np.asarray(frozen['weights']),np.broadcast_to(np.asarray(prior)[:,None],(2,8,64,64)))
    # No label is accepted by the memory module, including in this exact-freeze path.
    memory.write_gate.bias.value=jnp.array([-100.],jnp.float32)
    _,_,learned=memory.scan(sequence)
    assert np.all(learned['gamma_vis']==0)
    assert np.array_equal(learned['weights'],np.broadcast_to(np.asarray(prior)[:,None],(2,8,64,64)))
    memory.disable_vis_gate=True
    _,_,nogate=memory.scan(sequence,gate_override=jnp.zeros((2,8)))
    assert np.all(nogate['gamma_vis']==1)
    memory.write_gate.bias.value=jnp.array([100.],jnp.float32)
    _,_,changed=memory.scan(sequence)
    np.testing.assert_array_equal(changed['weights'],nogate['weights'])
    # Pooling remains differentiable all the way back to RGB.
    x=jnp.asarray(sequence['rgb'],jnp.float32)
    g=jax.grad(lambda image:jnp.sum(pooled_rgb(image)))(x)
    assert np.isfinite(g).all() and np.linalg.norm(g)>0
    # Warm compiled GPU recurrence with realistic batch=36; synchronize every sample.
    w=jnp.broadcast_to(memory.w0.value,(36,64,64))
    key=unit(jax.random.normal(jax.random.key(3),(36,8,64)))
    value=unit(jax.random.normal(jax.random.key(4),(36,8,64)))
    gate=jnp.full((36,8),.7)
    compiled=jax.jit(scan_writes)
    for _ in range(10): jax.block_until_ready(compiled(w,key,value,gate))
    times=[]
    for _ in range(100):
        start=time.perf_counter()
        jax.block_until_ready(compiled(w,key,value,gate))
        times.append((time.perf_counter()-start)*1000)
    median=float(np.median(times)); p95=float(np.percentile(times,95))
    assert p95<.5,(median,p95)
    passed('zero_initialized_dual_projection')
    passed('exact_write_freeze',dict(max_error=error,learned_threshold_freeze=True))
    passed('disable_vis_gate_hard_one')
    passed('differentiable_RGB_pooling')
    passed('eight_step_64x64_recurrence',dict(batch=36,median_ms=median,p95_ms=p95,iterations=100))
    del memory,sequence,compiled; gc.collect(); jax.clear_caches()

def test_full_model(ds,batch):
    from train_robomme_physttt import load_parameters
    config=GeneralSeqPhysTTTConfig()
    rng=jax.random.key(20261129)
    graph,params,_=load_parameters(config,rng)
    small=jax.tree.map(lambda x:jnp.asarray(x[:1]),batch)
    obs,actions,seq,labels=small
    # The final two visual observations are black in BOTH historical and current branches.
    seq=dict(seq,rgb=seq['rgb'].at[:,-2:].set(0))
    obs=dataclasses.replace(obs,images={k:jnp.full_like(v,-1.) for k,v in obs.images.items()})
    labels=labels.at[:,-2:].set(0)
    small=obs,actions,seq,labels
    offsets=dict(pk=jnp.zeros((1,8,64)),pv=jnp.zeros((1,8,64)),gate=jnp.zeros((1,8)))
    early=jnp.array([[1,1,1,1,1,1,0,0]],jnp.float32)

    def fm(base,adapter,off,batch):
        model=nnx.merge(graph,base)
        nnx.update(model.seq,adapter)
        obs,actions,seq,labels=batch
        _,metrics=model.compute_loss(rng,obs,actions,sequence=seq,labels=labels,return_metrics=True,
                                     offsets=off,temporal_grad_mask=early)
        return metrics['loss_fm'].mean()

    def equivalent(base,batch):
        model=nnx.merge(graph,base)
        obs,actions,seq,labels=batch
        ad,prefix,_=model.seq.scan(seq)
        original=model.embed_prefix(obs)
        extended=model.conditioned_prefix(obs,prefix)
        assert extended[0].shape[1]==original[0].shape[1]+2
        # Comparing predictions/loss also catches the zero-token softmax pitfall.
        base_loss=pi0.Pi0.compute_loss(model,rng,obs,actions,train=False).mean()
        _,metrics=model.compute_loss(rng,obs,actions,sequence=seq,labels=labels,return_metrics=True)
        return base_loss,metrics['loss_fm'].mean(),jnp.max(jnp.abs(ad)),jnp.max(jnp.abs(prefix)),extended[2][-2:]
    print('FULL_MODEL compiling zero-init equivalence',flush=True)
    ref,new,ad,prefix,ar=jax.jit(equivalent)(params,small)
    diff=abs(float(ref)-float(new))
    assert float(ad)==float(prefix)==0 and not np.asarray(ar).any()
    np.testing.assert_allclose(new,ref,rtol=3e-5,atol=3e-6)
    passed('real_pi05_base_step0_equivalence',dict(base_fm=float(ref),m2_fm=float(new),abs_error=diff,prefix_length_delta=2))
    print('FULL_MODEL compiling real FM gradient',flush=True)
    vg=jax.jit(jax.value_and_grad(fm,argnums=(1,2)))
    initial,(g0,_) = vg(params,params['seq'],offsets,small)
    assert float(optax.global_norm(g0['out_adarms']))>0
    # Zero output projections necessarily block upstream FM gradients at step zero.
    assert float(optax.global_norm(g0['pk']))==0 and float(optax.global_norm(g0['pv']))==0
    updated=jax.tree.map(lambda p,g:p-.001*g,params['seq'],g0)
    warmed,(grad,temporal)=vg(params,updated,offsets,small)
    norms={k:float(optax.global_norm(grad[name])) for k,name in [('pk','pk'),('pv','pv'),('gate','write_gate')]}
    per_frame={k:np.linalg.norm(np.asarray(v)[0,:6].reshape(6,-1),axis=1).tolist() for k,v in temporal.items()}
    assert all(np.isfinite(v) and v>0 for v in norms.values()),norms
    assert all(np.all(np.isfinite(v)) and min(v)>0 for v in per_frame.values()),per_frame
    passed('real_FM_causal_meta_gradients_after_one_projection_update',
           dict(loss_fm=float(warmed),parameter_norms=norms,first_six_frame_gradient_norms=per_frame,
                tail_two_visual_frames_occluded=True,step0_upstream_FM_zero_expected=True))
    # Vanilla uses the official loss function without an adapter or extra prefix tokens.
    vanilla=GeneralSeqPhysTTTConfig(mode='vanilla')
    abstract=nnx.eval_shape(lambda:vanilla.create(rng))
    vg_graph,vp=nnx.split(abstract,nnx.Param)
    assert 'seq' not in vp
    passed('vanilla_architecture_has_no_fast_weights')
    # Verify checkpoint serialization API with a small actual payload in the permitted directory.
    import orbax.checkpoint as ocp
    check_dir=ROOT/'audit/checkpoint-smoke'
    with ocp.CheckpointManager(check_dir,options=ocp.CheckpointManagerOptions(enable_async_checkpointing=False)) as manager:
        smoke_step=(manager.latest_step() or 0)+1
        manager.save(smoke_step,args=ocp.args.Composite(params=ocp.args.StandardSave({'params':updated.to_pure_dict()})))
        manager.wait_until_finished()
        restored=manager.restore(smoke_step,args=ocp.args.Composite(params=ocp.args.StandardRestore({'params':updated.to_pure_dict()})))
        for x,y in zip(jax.tree.leaves(updated.to_pure_dict()),jax.tree.leaves(restored.params['params'])):
            np.testing.assert_array_equal(x,y)
    passed('checkpoint_save_restore')

if __name__=='__main__':
    print('DEVICES '+str(jax.devices()),flush=True)
    test_memory()
    ds,batch=test_data()
    test_full_model(ds,batch)
    ds.close()
    report['all_passed']=True
    atomic_json(ROOT/'audit/tests.json',report)
    print('ALL ASSERTIONS PASSED',flush=True)

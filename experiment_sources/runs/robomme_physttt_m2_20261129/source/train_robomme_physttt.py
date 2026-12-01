"""Three-H800, full-parameter M2 Wave-1 training. Only --disable-vis-gate differs."""
import argparse, dataclasses, hashlib, json, logging, math, os, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
from openpi.models import model as api, gemma
from openpi.training import optimizer,sharding
from openpi.shared import array_typing
from robomme_data import ROOT,RoboMMEBatches,atomic_json
from robomme_physttt_pi0 import GeneralSeqPhysTTTConfig,SeqMemory

BASE=Path('/media/fulei/fuleivla/ecm_vla/cache/memharvest_v33/weights/pi05_base')

def load_parameters(config,rng,mesh=None):
    abstract=nnx.eval_shape(lambda:config.create(rng))
    graph,expected=nnx.split(abstract,nnx.Param)
    ref=expected.to_pure_dict()
    loaded=api.restore_params(BASE/'params',restore_type=np.ndarray)
    if set(loaded)=={'params'}: loaded=loaded['params']
    array_typing.check_pytree_equality(expected={k:v for k,v in ref.items() if k!='seq'},
                                     got=loaded,check_shapes=True,check_dtypes=False)
    if config.mode!='vanilla':
        adapter=SeqMemory(ref['action_in_proj']['kernel'].shape[-1],gemma.get_config(config.paligemma_variant).width,
                          rngs=nnx.Rngs(rng),disable_vis_gate=config.disable_vis_gate)
        loaded['seq']=jax.tree.map(np.asarray,nnx.state(adapter,nnx.Param).to_pure_dict())
    expected.replace_by_pure_dict(jax.tree.map(lambda shape,x:np.asarray(x,dtype=shape.dtype),ref,loaded))
    ps=sharding.fsdp_sharding(expected,mesh) if mesh is not None else None
    return graph,jax.device_put(expected,ps),ps

def update_function(graph,tx,mode):
    def objective(model,rng,batch):
        observation,actions,sequence,labels=batch
        total,metrics=model.compute_loss(rng,observation,actions,sequence=sequence,labels=labels,
                                        train=True,return_metrics=True)
        return jnp.mean(total),jax.tree.map(jnp.mean,metrics)
    vg=nnx.value_and_grad(objective,has_aux=True)
    def update(params,opt_state,ema,rng,batch):
        (_,metrics),grads=vg(nnx.merge(graph,params),rng,batch)
        updates,opt_state=tx.update(grads,opt_state,params)
        params=optax.apply_updates(params,updates)
        ema=jax.tree.map(lambda a,p:.999*a+.001*p,ema,params)
        metrics['grad_norm']=optax.global_norm(grads)
        for short,name in [('pk','pk'),('pv','pv'),('gate','write_gate')]:
            metrics['grad_'+short]=optax.global_norm(grads['seq'][name]) if mode!='vanilla' else jnp.float32(0)
        return params,opt_state,ema,metrics
    return update

def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',choices=('m2_ours','m2_nogate'),required=True)
    p.add_argument('--disable-vis-gate',action='store_true')
    p.add_argument('--mode',choices=('seq','vanilla'),default='seq')
    p.add_argument('--steps',type=int,default=20000)
    p.add_argument('--micro-batch',type=int,default=36)
    p.add_argument('--seed',type=int,default=20261129)
    p.add_argument('--p-occ',type=float,default=.30)
    p.add_argument('--lambda-vis',type=float,default=.05)
    p.add_argument('--first-checkpoint',type=int,default=2000)
    p.add_argument('--checkpoint-interval',type=int,default=4000)
    return p.parse_args()

def main():
    args=parse_args(); out=ROOT/'runs'/args.run
    out.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',force=True)
    if jax.device_count()!=3 or args.micro_batch%3: raise ValueError('Require 3 GPUs and batch divisible by 3')
    assert 0<=args.p_occ<=1 and args.steps>=args.first_checkpoint
    config=GeneralSeqPhysTTTConfig(disable_vis_gate=args.disable_vis_gate,mode=args.mode,lambda_vis=args.lambda_vis)
    details=dict(vars(args),model=dataclasses.asdict(config),batch_size=args.micro_batch,
                 base=str(BASE),pid=os.getpid(),ppid=os.getppid(),sid=os.getsid(0),
                 devices=[str(d) for d in jax.devices()],runtime_env={k:os.environ.get(k) for k in ('XLA_FLAGS','CUDA_VISIBLE_DEVICES','JAX_COMPILATION_CACHE_DIR','NCCL_DEBUG')},supervision_stride=1,execution_horizon=16,
                 normalization='official 7-joint delta then q01/q99',effective_gate='sigmoid with learned p<0.5 freeze; straight-through derivative',
                 source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'source').glob('*') if p.is_file()},
                 dataset_sha256=hashlib.sha256((ROOT/'audit/dataset.json').read_bytes()).hexdigest())
    atomic_json(out/'config.json',details)
    logging.info('M2 initialization: %s',details['devices'])
    dataset=RoboMMEBatches()
    mesh=sharding.make_mesh(3)
    ds=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    rep=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec())
    rng=jax.random.key(args.seed)
    graph,params,ps=load_parameters(config,rng,mesh)
    schedule=optimizer.CosineDecaySchedule(warmup_steps=100,peak_lr=5e-5,decay_steps=args.steps,decay_lr=5e-6)
    tx=optimizer.create_optimizer(optimizer.AdamW(),schedule)
    ospec=sharding.fsdp_sharding(jax.eval_shape(tx.init,params),mesh)
    opt_state=jax.jit(tx.init,in_shardings=(ps,),out_shardings=ospec)(params)
    ema=jax.jit(lambda p:jax.tree.map(jnp.copy,p),in_shardings=(ps,),out_shardings=ps)(params)
    count=sum(x.size for x in jax.tree.leaves(params))
    atomic_json(out/'model-info.json',dict(parameters=count,trainable_parameters=count,
                adapter_parameters=sum(x.size for x in jax.tree.leaves(params['seq'])) if args.mode!='vanilla' else 0,
                feature_dim=209,history_length=8,fast_weight_shape=[64,64],extra_prefix_tokens=2,
                current_dim=128,readout_dim=64,action_dim=32,robot_action_dim=8,action_horizon=20,
                max_token_len=200,discrete_state_input=False,lr=dataclasses.asdict(schedule),ema_decay=.999))
    def probe_features(base,sequence):
        return nnx.merge(graph,base).seq.features(sequence)
    def probe_vis(base,features,labels):
        logits=nnx.merge(graph,base).seq.encode_writes(features)[2]
        return optax.sigmoid_binary_cross_entropy(logits,labels).mean()
    feature_fn=jax.jit(probe_features,in_shardings=(ps,ds),out_shardings=ds)
    probe_fn=jax.jit(probe_vis,in_shardings=(ps,ds,ds),out_shardings=rep)
    fixed_features=fixed_labels=None
    initial_probe=None
    train=jax.jit(update_function(graph,tx,args.mode),in_shardings=(ps,ospec,ps,rep,ds),
                  out_shardings=(ps,ospec,ps,rep),donate_argnums=(0,1,2))
    logging.info('Loaded pi05_base: %d full trainable parameters; compiling batch=%d',count,args.micro_batch)
    manager_options=ocp.CheckpointManagerOptions(max_to_keep=4,keep_period=4000,enable_async_checkpointing=False)
    with ocp.CheckpointManager(out/'checkpoints',options=manager_options) as checkpoints, ThreadPoolExecutor(max_workers=1) as prefetch:
        start=checkpoints.latest_step() or 0
        if start:
            restored=checkpoints.restore(start,args=ocp.args.Composite(
                params=ocp.args.StandardRestore({'params':ema.to_pure_dict()}),
                training=ocp.args.StandardRestore(dict(params=params.to_pure_dict(),opt_state=opt_state))))
            params.replace_by_pure_dict(restored.training['params']); opt_state=restored.training['opt_state']
            ema.replace_by_pure_dict(restored.params['params'])
        future=prefetch.submit(dataset.batch,start,args.micro_batch,args.seed,args.p_occ)
        for step in range(start+1,args.steps+1):
            begin=time.monotonic()
            host_batch=future.result()
            signature=hashlib.sha256()
            for leaf in jax.tree.leaves(host_batch):
                signature.update(np.ascontiguousarray(leaf).tobytes())
            batch=jax.device_put(host_batch,ds)
            if initial_probe is None and args.mode!='vanilla':
                fixed_features=feature_fn(params,batch[2])
                fixed_labels=batch[3]
                initial_probe=float(probe_fn(params,fixed_features,fixed_labels))
                atomic_json(out/'probe.json',dict(initial_loss_vis=initial_probe,initial_step=start))
            if step<args.steps: future=prefetch.submit(dataset.batch,step,args.micro_batch,args.seed,args.p_occ)
            with sharding.set_mesh(mesh):
                params,opt_state,ema,metrics=train(params,opt_state,ema,jax.random.fold_in(rng,step),batch)
            row={k:float(v) for k,v in metrics.items()}
            if not all(math.isfinite(v) for v in row.values()): raise FloatingPointError(row)
            row.update(step=step,s_per_step=time.monotonic()-begin,lr=float(schedule.create()(step-1)),
                       batch_sha256=signature.hexdigest())
            if args.mode!='vanilla' and (step%20==0 and step<=100 or step%1000==0):
                current_probe=float(probe_fn(params,fixed_features,fixed_labels))
                if not math.isfinite(current_probe): raise FloatingPointError('Visibility probe is nonfinite')
                atomic_json(out/'probe.json',dict(initial_loss_vis=initial_probe,initial_step=start,
                            step=step,loss_vis=current_probe,change=current_probe-initial_probe))
            with (out/'metrics.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
            atomic_json(out/'latest.json',row)
            print('METRIC '+json.dumps(row),flush=True)
            if step==args.first_checkpoint or step%args.checkpoint_interval==0 or step==args.steps:
                checkpoints.save(step,args=ocp.args.Composite(
                    params=ocp.args.StandardSave({'params':ema.to_pure_dict()}),
                    training=ocp.args.StandardSave(dict(params=params.to_pure_dict(),opt_state=opt_state))))
                checkpoints.wait_until_finished()
                atomic_json(out/'checkpoint.json',dict(step=step,path=str(out/'checkpoints'/str(step))))
    dataset.close()

if __name__=='__main__':
    main()

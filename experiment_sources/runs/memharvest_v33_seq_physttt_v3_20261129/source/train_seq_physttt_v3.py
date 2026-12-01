"""Train A6-v3 SeqPhysTTT-Rel-v3-pi0.5, isolated 2-H800 full fine-tuning."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json, logging, math, time
from pathlib import Path
import numpy as np
from flax import nnx
import jax
import jax.numpy as jnp
import optax
import orbax.checkpoint as ocp
from openpi.models import model as model_api
from openpi.shared import normalize, array_typing
from openpi.training import optimizer, sharding
from train_physttt_rel_pi05 import Batches as ReferenceBatches, PROMPTS, atomic_json, BATCH_SIZE, ACTION_DIM, ACTION_HORIZON, TOKEN_LENGTH
from seq_physttt_v3_pi0 import SeqPhysTTTPi0Config, SeqMemory, encode_frame, pooled_rgb, rm75_fk, ANCHOR_CHANNELS, LENGTH

ROOT = Path(__file__).resolve().parents[1]
SAFE_ENVELOPE_M, SAFE_CLEARANCE_M = .065, .015


def causal_indices(frame, stride=4):
    return np.maximum(0, frame - stride*np.arange(LENGTH-1,-1,-1))


def physical_labels(raw, info):
    if info['center_m'] is None:
        return 0., 0.
    tcp, _ = rm75_fk(raw[:7])
    dist = float(np.linalg.norm(tcp-np.asarray(info['center_m'])))
    clearance = min((np.linalg.norm(tcp-np.asarray(c))-float(r)-.035 for c,r in info.get('neighbors', [])), default=.30)
    safe = float(dist <= float(info['radius_m'])+SAFE_ENVELOPE_M and clearance > SAFE_CLEARANCE_M)
    return safe, dist


def window_anchor_info(info, rng, *, center_jitter_m=.005, radius_jitter_m=.002,
                       neighbor_drop_prob=.10):
    """One static sensor error per window; labels always use the clean original."""
    if info['center_m'] is None:
        return dict(info)
    center = np.asarray(info['center_m'], np.float64) + rng.normal(0., center_jitter_m, 3)
    radius = float(np.clip(float(info['radius_m']) + rng.normal(0., radius_jitter_m), .015, .060))
    neighbors = []
    for c, radius_n in info.get('neighbors', []):
        if rng.random() >= neighbor_drop_prob:
            neighbors.append(((np.asarray(c, np.float64) + rng.normal(0., center_jitter_m, 3)).tolist(), radius_n))
    return {**info, 'center_m': center.tolist(), 'radius_m': radius, 'neighbors': neighbors}


def visibility_label(dist, pick, cutout_occ=False):
    return float(1. / (1. + np.exp(-np.clip((dist-.085)/.020, -80., 80.)))) if pick and not cutout_occ else 0.


class Batches(ReferenceBatches):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.phase_labels = []
        for record, motion in zip(self.records, self.motion):
            info = self.physttt_anchors[record['episode']]
            phase = np.zeros(len(motion), np.float32)
            # Offline imitation-event labels only; never inference gates/features.
            if record['kind']=='S' and info['center_m'] is not None:
                from phys_ttt_pi0 import _RM75_LINKS
                raw=motion[:,0].astype(np.float64)
                pos=np.zeros((len(raw),3)); rot=np.broadcast_to(np.eye(3),(len(raw),3,3)).copy()
                for offset,base_rot,joint in _RM75_LINKS:
                    pos+=np.einsum('bij,j->bi',rot,offset)
                    rot=rot@base_rot
                    if joint is not None:
                        c,si=np.cos(raw[:,joint]),np.sin(raw[:,joint])
                        rz=np.zeros_like(rot); rz[:,0,0]=c; rz[:,0,1]=-si; rz[:,1,0]=si; rz[:,1,1]=c; rz[:,2,2]=1.
                        rot=rot@rz
                distance=np.linalg.norm(pos-np.asarray(info['center_m']),axis=-1)
                grasped=False
                for t in range(len(raw)):
                    if raw[t,7]>=.65:
                        grasped=False
                    if raw[t,7]<.45 and distance[t]<.11:
                        grasped=True
                    phase[t]=float(grasped)
            self.phase_labels.append(phase)

    def batch(self, step, micro_batch, seed, *, augment=True):
        pairs = self.sample_pairs(step, micro_batch, seed)
        rng = np.random.default_rng(np.random.SeedSequence([seed+9973,step]))
        n = len(pairs)
        frames = np.stack(list(self.frame_workers.map(self.read_frame,pairs)))
        histories = [causal_indices(int(f)) for _,f in pairs]
        history_pairs = [(idx,int(t)) for (idx,_),hist in zip(pairs,histories) for t in hist[:-1]]
        summaries = list(self.frame_workers.map(lambda pair: pooled_rgb(self.read_frame(pair)), history_pairs))
        seq = dict(state=np.zeros((n,4,32),np.float32), proprio=np.zeros((n,4,23),np.float32),
                   visual=np.zeros((n,4,96),np.float32), observed=np.zeros((n,4),np.float32))
        labels = dict(vis=np.zeros((n,4),np.float32),cutout=np.zeros((n,4),np.float32),safe=np.zeros(n,np.float32),phase=np.zeros(n,np.float32),
                      dist=np.zeros(n,np.float32),pick=np.zeros(n,np.float32))
        actions = np.zeros((n,ACTION_HORIZON,ACTION_DIM),np.float32)
        tokens,masks=[],[]
        q01,scale=self.options
        for i,((index,frame),hist) in enumerate(zip(pairs,histories)):
            record,motion=self.records[index],self.motion[index]
            info=self.physttt_anchors[record['episode']]
            pick = record['kind']=='S' and info['center_m'] is not None
            # Reuse the same noisy anchor for all four frames (A5 5mm/2mm regularization).
            noisy_info = window_anchor_info(info, rng, center_jitter_m=self.center_jitter_m,
                radius_jitter_m=self.radius_jitter_m, neighbor_drop_prob=self.neighbor_drop_prob) if augment and pick else info
            tail_k=int(rng.integers(1,3)) if augment and pick and rng.random()<self.arm_occlusion_prob else 0
            # One rectangle is applied consistently to all hidden history summaries;
            # only the current full-resolution RGB views go into PaliGemma.
            if tail_k:
                h,w=map(int,rng.integers(64,129,size=2))
                y,x=int(rng.integers(32,256-h+1)),int(rng.integers(0,256-w+1))
                frames[i,0,y:y+h,x:x+w]=-1.
            for ell,t in enumerate(hist):
                raw,prev=motion[t,0],motion[max(0,t-1),0]
                norm=2.*(raw-q01[0])/scale[0]-1.
                state,prop=encode_frame(norm,raw,prev,noisy_info,record['kind'],self.geo_stats)
                cutout_occ = bool(tail_k and ell>=4-tail_k)
                _, dist = physical_labels(raw, info) if pick else (0., 0.)
                visible = visibility_label(dist, pick, cutout_occ)
                if cutout_occ:
                    state[ANCHOR_CHANNELS]=0.
                    state[27:29]=0.  # Remove target-derived legacy gates as well.
                seq['state'][i,ell],seq['proprio'][i,ell]=state,prop
                seq['observed'][i,ell]=float(pick and not cutout_occ)
                labels['vis'][i,ell]=visible
                labels['cutout'][i,ell]=float(cutout_occ)
                if ell==3:
                    summary=pooled_rgb(frames[i])
                elif tail_k and ell>=4-tail_k:
                    hidden=self.read_frame((index,int(t)))
                    hidden[0,y:y+h,x:x+w]=-1.
                    summary=pooled_rgb(hidden)
                else:
                    summary=summaries[i*3+ell]
                seq['visual'][i,ell]=summary
            labels['pick'][i]=float(pick)
            if pick:
                labels['safe'][i],labels['dist'][i]=physical_labels(motion[frame,0],info)
                labels['phase'][i]=self.phase_labels[index][frame]
            tail=np.minimum(frame+np.arange(ACTION_HORIZON),len(motion)-1)
            actions[i,:,:8]=2.*(motion[tail,1]-q01[1])/scale[1]-1.
            token,mask=self.encoder.tokenize(PROMPTS[record['kind']],seq['state'][i,-1,:8])
            if mask.all():
                raise ValueError('State/prompt exceeded token budget')
            tokens.append(token.astype(np.int32)); masks.append(mask)
        def group(a):
            return np.ascontiguousarray(a).reshape(n//micro_batch,micro_batch,*a.shape[1:])
        valid=np.ones(n,bool)
        observation=model_api.Observation(images={'base_0_rgb':group(frames[:,0]),'left_wrist_0_rgb':group(frames[:,1])},
            image_masks={'base_0_rgb':group(valid),'left_wrist_0_rgb':group(valid)},state=group(seq['state'][:,-1]),
            tokenized_prompt=group(np.stack(tokens)),tokenized_prompt_mask=group(np.stack(masks)))
        return observation,group(actions),group(np.arange(n)<BATCH_SIZE),jax.tree.map(group,seq),jax.tree.map(group,labels)


def load_parameters(base, config, rng, mesh=None):
    abstract=nnx.eval_shape(lambda: config.create(rng))
    graph,expected=nnx.split(abstract,nnx.Param)
    ref=expected.to_pure_dict()
    from openpi.models.gemma import get_config
    adapter=SeqMemory(ref['action_in_proj']['kernel'].shape[-1],get_config(config.paligemma_variant).width,rngs=nnx.Rngs(rng))
    concrete=jax.tree.map(np.asarray,nnx.state(adapter,nnx.Param).to_pure_dict())
    loaded=model_api.restore_params(base/'params',restore_type=np.ndarray)
    if set(loaded)=={'params'}:
        loaded=loaded['params']
    array_typing.check_pytree_equality(expected={k:v for k,v in ref.items() if k!='seq'},got=loaded,check_shapes=True,check_dtypes=False)
    loaded['seq']=concrete
    merged=jax.tree.map(lambda shape,x:np.asarray(x,dtype=shape.dtype),ref,loaded)
    expected.replace_by_pure_dict(merged)
    ps=sharding.fsdp_sharding(expected,mesh) if mesh is not None else None
    params=jax.device_put(expected,ps)
    return graph,params,ps


def initialize(base,mesh,rng,schedule,config):
    graph,params,ps=load_parameters(base,config,rng,mesh)
    tx=optimizer.create_optimizer(optimizer.AdamW(),schedule)
    os=sharding.fsdp_sharding(jax.eval_shape(tx.init,params),mesh)
    opt_state=jax.jit(tx.init,in_shardings=(ps,),out_shardings=os)(params)
    count=sum(x.size for x in jax.tree.leaves(params))
    adapter_count=sum(x.size for x in jax.tree.leaves(params['seq']))
    atomic_json(ROOT/'train/model-info.json',dict(model='A6-v3 SeqPhysTTT-Rel-v3-pi0.5',parameters=count,
        trainable_parameters=count,adapter_parameters=adapter_count,fast_dim=64,rel_dim=128,length=4,stride=4,occlusion_prob=.30,
        center_jitter_m=.005,radius_jitter_m=.002,write_gate_inputs=['proprio','vis'],
        auxiliary_weights=dict(vis=.02,safe=.02,phase=.015,dist=.02),
        prefix_input_dim=192,adarms_input_dim=256,extra_prefix_tokens=2,online_reset_prior_each_window=True,
        safe_envelope_m=SAFE_ENVELOPE_M,safe_clearance_m=SAFE_CLEARANCE_M,base=str(base)))
    logging.info('Loaded official pi05_base; total/trainable=%s; A6-v3 adapter=%s',f'{count:,}',f'{adapter_count:,}')
    return graph,params,ps,opt_state,os,tx


def update_function(graph,tx,micro_count,padded):
    def loss(model,rng,batch):
        observation,actions,valid,sequence,labels=batch
        totals,metrics=model.compute_loss(rng,observation,actions,sequence=sequence,labels=labels,train=True,return_metrics=True)
        def reduce(x):
            return jnp.sum(jnp.where(valid,x,0.))/BATCH_SIZE if padded else jnp.mean(x)
        return reduce(totals),jax.tree.map(reduce,metrics)
    vg=nnx.value_and_grad(loss,has_aux=True)
    def step(params,opt_state,ema,rng,batches):
        def accumulate(total,inputs):
            key,batch=inputs
            (_,metrics),grads=vg(nnx.merge(graph,params),key,batch)
            return jax.tree.map(jnp.add,total,grads),metrics
        zero=jax.tree.map(jnp.zeros_like,params)
        grad_sum,metrics=jax.lax.scan(accumulate,zero,(jax.random.split(rng,micro_count),batches))
        grads=grad_sum if padded else jax.tree.map(lambda x:x/micro_count,grad_sum)
        metrics=jax.tree.map(jnp.sum if padded else jnp.mean,metrics)
        updates,opt_state=tx.update(grads,opt_state,params)
        params=optax.apply_updates(params,updates)
        ema=jax.tree.map(lambda a,p:.999*a+.001*p,ema,params)
        metrics['grad_norm']=optax.global_norm(grads)
        metrics['grad_gate']=optax.global_norm(grads['seq']['write_gate'])
        metrics['grad_pk']=optax.global_norm(grads['seq']['pk'])
        metrics['grad_pv']=optax.global_norm(grads['seq']['pv'])
        return params,opt_state,ema,metrics
    return step


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared',type=Path,required=True)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=20000)
    parser.add_argument('--micro-batch',type=int,default=32)
    parser.add_argument('--seed',type=int,default=20261129)
    parser.add_argument('--first-checkpoint',type=int,default=2000)
    parser.add_argument('--checkpoint-interval',type=int,default=4000)
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',force=True)
    out=ROOT/'train'
    atomic_json(out/'config.json', {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()})
    if jax.device_count()!=2:
        raise RuntimeError('A6-v3 training requires exactly two H800 GPUs')
    jax.config.update('jax_compilation_cache_dir',str(ROOT/'jax_cache'))
    records=json.loads((args.prepared/'validated.json').read_text())['records']
    if len({x['episode'] for x in records})!=4450:
        raise ValueError('Expected 4450 validated episodes')
    logging.info('JAX devices: %s; preparing causal episode data',jax.devices())
    dataset=Batches(args.prepared,records,json.loads((ROOT/'physttt_anchors.json').read_text()),json.loads((out/'assets/geo_stats.json').read_text()))
    normalize.save(out/'assets',dataset.stats)
    micro_count=math.ceil(BATCH_SIZE/args.micro_batch); padded=micro_count*args.micro_batch>BATCH_SIZE
    mesh=sharding.make_mesh(2)
    ds=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec(None,sharding.DATA_AXIS))
    replicated=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec())
    schedule=optimizer.CosineDecaySchedule(warmup_steps=500,peak_lr=2.5e-5,decay_steps=args.steps,decay_lr=2.5e-6)
    config=SeqPhysTTTPi0Config(action_horizon=ACTION_HORIZON,max_token_len=TOKEN_LENGTH)
    rng=jax.random.key(args.seed)
    graph,params,ps,opt_state,os,tx=initialize(args.base,mesh,rng,schedule,config)
    ema=jax.jit(lambda p:jax.tree.map(jnp.copy,p),in_shardings=(ps,),out_shardings=ps)(params)
    train=jax.jit(update_function(graph,tx,micro_count,padded),in_shardings=(ps,os,ps,replicated,ds),
                  out_shardings=(ps,os,ps,replicated),donate_argnums=(0,1,2))
    with ocp.CheckpointManager(out/'checkpoints',options=ocp.CheckpointManagerOptions(max_to_keep=4,keep_period=5000,enable_async_checkpointing=False)) as checkpoints, ThreadPoolExecutor(max_workers=1) as pool:
        start=checkpoints.latest_step() or 0
        if start:
            state=checkpoints.restore(start,args=ocp.args.Composite(params=ocp.args.StandardRestore({'params':ema.to_pure_dict()}),training=ocp.args.StandardRestore(dict(params=params.to_pure_dict(),opt_state=opt_state))))
            params.replace_by_pure_dict(state.training['params']); opt_state=state.training['opt_state']; ema.replace_by_pure_dict(state.params['params'])
        future=pool.submit(dataset.batch,start,args.micro_batch,args.seed)
        began=time.monotonic()
        for step_num in range(start+1,args.steps+1):
            step_started=time.monotonic()
            batch=jax.device_put(future.result(),ds)
            if step_num<args.steps:
                future=pool.submit(dataset.batch,step_num,args.micro_batch,args.seed)
            with sharding.set_mesh(mesh):
                params,opt_state,ema,metrics=train(params,opt_state,ema,jax.random.fold_in(rng,step_num),batch)
            row={k:float(v) for k,v in metrics.items()}
            if not all(math.isfinite(v) for v in row.values()):
                raise FloatingPointError(f'Non-finite metrics at step {step_num}: {row}')
            row.update(step=step_num,elapsed_s=round(time.monotonic()-began,2),s_per_step=round(time.monotonic()-step_started,4))
            atomic_json(out/'progress.json',row)
            with (out/'metrics.jsonl').open('a') as f:
                f.write(json.dumps(row)+'\n')
            save=step_num==args.first_checkpoint or step_num%args.checkpoint_interval==0 or step_num==args.steps
            if step_num<=10 or step_num%10==0 or save:
                logging.info('METRICS %s',json.dumps(row,sort_keys=True))
            if save:
                checkpoints.save(step_num,args=ocp.args.Composite(params=ocp.args.StandardSave({'params':ema.to_pure_dict()}),training=ocp.args.StandardSave(dict(params=params.to_pure_dict(),opt_state=opt_state))))
                checkpoints.wait_until_finished()
                atomic_json(out/'last-checkpoint.json',dict(step=step_num,path=str(out/'checkpoints'/str(step_num))))
                logging.info('Saved A6-v3 checkpoint %d',step_num)
    atomic_json(out/'completed.json',dict(steps=args.steps,elapsed_s=round(time.monotonic()-began,2)))

if __name__=='__main__':
    main()

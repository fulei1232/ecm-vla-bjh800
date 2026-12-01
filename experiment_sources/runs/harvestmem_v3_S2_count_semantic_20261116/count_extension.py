"""Experiment-local auxiliary count supervision. Count targets never enter policy inputs."""
from __future__ import annotations
import dataclasses, json, pickle
from pathlib import Path
import numpy as np
import flax.struct
import flax.nnx as nnx
import jax
import jax.numpy as jnp
from openpi import transforms
from mme_vla_suite.models.integration.history_observation import HistAugObservation
from mme_vla_suite.models.integration.history_pi0 import HistoryPi0, HistoryPi0Config
from mme_vla_suite.models.config.utils import get_history_config
from mme_vla_suite.policies.robomme_policy import RoboMMEInputs
from mme_vla_suite.shared.mem_buffer import MemoryBuffer
from memory_management.action_representation import AbsoluteJointDataConfig

ROOT=Path('/media/fulei/fuleivla/ecm_vla')
RUN=ROOT/'runs/harvestmem_v3_S2_count_semantic_20261116'
SOURCE=ROOT/'data/harvestmem_v3_dataset_20261110'

@flax.struct.dataclass
class CountObservation(HistAugObservation):
    count_target: object = None
    phase_target: object = None
    @classmethod
    def from_dict(cls,data):
        base=HistAugObservation.from_dict(data)
        return cls(**{f.name:getattr(base,f.name) for f in dataclasses.fields(base)},
                   count_target=data['count_target'],phase_target=data['phase_target'])

@dataclasses.dataclass(frozen=True)
class CountInputs(RoboMMEInputs):
    def __call__(self,data):
        out=super().__call__(data)
        # Supervised targets are separate observation fields, never state tokens or memory tokens.
        if 'count_target' in data:
            out['count_target']=data['count_target'];out['phase_target']=data['phase_target']
        return out

@dataclasses.dataclass(frozen=True)
class CountDataConfig(AbsoluteJointDataConfig):
    def create(self,assets_dirs,model_config):
        out=super().create(assets_dirs,model_config)
        repack=out.repack_transforms.inputs
        assert len(repack)==1 and isinstance(repack[0],transforms.RepackTransform)
        mapping={**repack[0].structure,'count_target':'count_target','phase_target':'phase_target'}
        return dataclasses.replace(out,
            repack_transforms=transforms.Group(inputs=[transforms.RepackTransform(mapping)]),
            data_transforms=transforms.Group(inputs=[CountInputs(model_config.model_type)],outputs=out.data_transforms.outputs))

@dataclasses.dataclass(frozen=True)
class CountConfig(HistoryPi0Config):
    count_loss_weight: float = .05
    def create(self,rng):
        config=dataclasses.replace(self,history_config=get_history_config(self.history_config))
        return CountModel(config,rngs=nnx.Rngs(rng))

class CountModel(HistoryPi0):
    def __init__(self,config,rngs):
        super().__init__(config,rngs=rngs)
        self.count_loss_weight=config.count_loss_weight
        self.count_frame=nnx.Linear(1024,64,rngs=rngs)
        self.count_sequence=nnx.Linear(32*64,128,rngs=rngs)
        self.count_output=nnx.Linear(128,3,rngs=rngs)
    def count_logits(self,obs):
        memory=self.embed_memory(obs)[0].astype(jnp.float32)
        mask=obs.static_mask.reshape(-1,32,16,1)
        x=(memory.reshape(-1,32,16,1024)*mask).sum(2)/jnp.maximum(mask.sum(2),1)
        x=(x-x.mean(-1,keepdims=True))/jnp.sqrt(x.var(-1,keepdims=True)+1e-5)
        x=jax.nn.gelu(self.count_frame(x))*jnp.any(mask,axis=2)
        x=jax.nn.gelu(self.count_sequence(x.reshape(x.shape[0],-1)))
        return self.count_output(x).astype(jnp.float32)
    def compute_loss(self,rng,observation,actions,*,train=False):
        flow,_=super().compute_loss(rng,observation,actions,train=train)
        logits=self.count_logits(observation)
        label=observation.count_target.astype(jnp.int32)
        ce=-jnp.take_along_axis(jax.nn.log_softmax(logits),label[:,None],axis=-1)[:,0]
        per_sample=flow.mean(-1)
        stats={'flow_loss':per_sample.mean(),'count_ce':ce.mean(),'count_accuracy':(logits.argmax(-1)==label).mean()}
        for i,name in enumerate(['start','continue','stop','manipulation','pair']):
            mask=(observation.phase_target==i).astype(jnp.float32)
            stats['flow_'+name]=(per_sample*mask).sum()/jnp.maximum(mask.sum(),1)
        return flow+self.count_loss_weight*ce[:,None],stats

def history_indices(t,static,variant):
    """Repeat only observed stationary frames; original events/order remain in the virtual prefix."""
    if variant==0:return np.linspace(0,t,min(32,t+1),dtype=np.int64)
    rng=np.random.default_rng(1009+variant*7919)
    repeats=np.ones(t+1,dtype=np.int32)
    # Durations are independent of count/phase/oracle information.
    for start in range(0,t+1,16):
        repeats[start:start+16]=np.where(static[start:min(start+16,t+1)],int(rng.integers(2,10)),1)
    virtual=np.repeat(np.arange(t+1),repeats)
    assert virtual[0]==0 and virtual[-1]==t and np.array_equal(np.unique(virtual),np.arange(t+1))
    return virtual[np.linspace(0,len(virtual)-1,min(32,t+1),dtype=np.int64)]

class CountDataset:
    def __init__(self,dataset_path,data_config,history_config,action_horizon,**kwargs):
        self.path=Path(dataset_path);self.settings=json.loads((self.path/'settings.json').read_text())
        self.rows=json.loads((RUN/'sample_manifest.json').read_text());self.episodes={};self.horizon=action_horizon
        self.norm=data_config.norm_stats['state'];self.quantile=data_config.use_quantile_norm
        self.buffer=MemoryBuffer(num_views=1,img_emb_dim=2048,pos_emb_dim=768,state_emb_dim=8,token_drop_stride=8)
    def __len__(self):return len(self.rows)
    def episode(self,ep):
        if ep not in self.episodes:
            d=RUN/f'episodes/{ep}';meta=json.loads((d/'metadata.json').read_text())
            self.episodes[ep]=(meta,np.load(d/'features.npy',mmap_mode='r'),np.load(d/'positions.npy',mmap_mode='r'),np.load(d/'states.npy',mmap_mode='r'),np.load(d/'counts.npy'),np.load(d/'static.npy'))
        return self.episodes[ep]
    def sample(self,ep,t):
        meta,*_=self.episode(ep)
        with (SOURCE/f'data/{meta["first_source_sample"]+t-30}.pkl').open('rb') as f:return pickle.load(f)
    def pack(self,ep,t,variant=0,current_t=None):
        meta,img,pos,state,count,static=self.episode(ep)
        ids=history_indices(t,static,variant)
        out_img=np.zeros((512,2048),np.float32);out_pos=np.zeros((512,768),np.float32);out_state=np.zeros((512,8),np.float32);mask=np.zeros(512,bool)
        for rank,frame in enumerate(ids):
            image_frame=current_t if current_t is not None and rank==len(ids)-1 else frame
            sl=slice(rank*16,(rank+1)*16)
            out_img[sl]=img[image_frame]
            out_pos[sl]=pos[rank if self.settings['temporal_index']=='order' else frame]
            out_state[sl]=state[image_frame];mask[sl]=True
        if self.quantile:out_state=(out_state-self.norm.q01)/(self.norm.q99-self.norm.q01+1e-6)*2.-1.
        else:out_state=(out_state-self.norm.mean)/(self.norm.std+1e-6)
        return {'static_image_emb':out_img,'static_pos_emb':out_pos,'static_state_emb':out_state.astype(np.float32),'static_mask':mask}
    def __getitem__(self,index):
        row=self.rows[index];ep,t=row['episode'],row['t'];data=self.sample(ep,t)
        experiment=self.settings['experiment'];current=row.get('common_t') if experiment else None
        if current is not None:
            other=self.sample(ep,current)
            for key in ['image','wrist_image','state']:data[key]=other[key]
        data.update(self.pack(ep,t,row['variant'] if experiment else 0,current))
        data['count_target']=np.int32(self.episode(ep)[4][t]);data['phase_target']=np.int32(row['phase'])
        for key in ['simple_subgoal_online','grounded_subgoal_online']:data.pop(key)
        for key in ['recur_image_emb','recur_pos_emb','recur_state_emb','recur_mask']:data[key]=None
        return data

def install_training_loader():
    from mme_vla_suite.training import dataloader
    dataloader.RoboMMEDataset=CountDataset;dataloader.HistAugObservation=CountObservation

@dataclasses.dataclass(frozen=True)
class AuditedInitLoader:
    original: object
    arm: str
    def load(self, params):
        from flax.traverse_util import flatten_dict
        loaded=self.original.load(params)
        missing=["/".join(map(str,k)) for k,v in flatten_dict(loaded).items() if isinstance(v,jax.ShapeDtypeStruct)]
        assert len(missing)==6 and all(k.split('/')[0] in {'count_frame','count_sequence','count_output'} for k in missing),missing
        (RUN/f'{self.arm}_initialization_audit.json').write_text(json.dumps({'missing_only_new_head_parameters':missing,'existing_core_weights_all_loaded':True},indent=2))
        return loaded

def make_config(spec):
    from finetune_event_keyframes import train_config
    config=train_config(spec)
    model=CountConfig(**{f.name:getattr(config.model,f.name) for f in dataclasses.fields(config.model)},count_loss_weight=spec['count_loss_weight'])
    data=CountDataConfig(**{f.name:getattr(config.data,f.name) for f in dataclasses.fields(config.data)})
    return dataclasses.replace(config,model=model,data=data,keep_period=100,weight_loader=AuditedInitLoader(config.weight_loader,spec['arm']))

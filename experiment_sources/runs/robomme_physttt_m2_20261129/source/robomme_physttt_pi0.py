"""General RoboMME Seq-PhysTTT: RGB/proprioception only; no task-specific geometry."""
import dataclasses
from flax import nnx
import jax
import jax.numpy as jnp
import optax
from openpi.models import model as api, pi0, pi0_config, gemma

LENGTH, FAST_DIM, CURRENT_DIM, FEATURE_DIM = 8,64,128,209

def unit(x):
    return x/jnp.maximum(jnp.linalg.norm(x,axis=-1,keepdims=True),1e-6)

def pooled_rgb(rgb):
    """Differentiable 4x4 RGB mean/std, two cameras, no historical ViT."""
    x=jnp.asarray(rgb,jnp.float32)/127.5-1.
    b,l,v,h,w,c=x.shape
    x=x.reshape(b,l,v,4,h//4,4,w//4,c)
    mean=jnp.mean(x,axis=(4,6))
    variance=jnp.mean(jnp.square(x-mean[:,:,:,:,None,:,None,:]),axis=(4,6))
    std=jnp.sqrt(variance+1e-6)
    return jnp.concatenate([mean.reshape(b,l,-1),std.reshape(b,l,-1)],-1)

def recurrence(w,k,v,gamma,eta=.08):
    error=v-jnp.einsum('bij,bj->bi',w,k)
    candidate=w+eta*gamma[:,None,None]*error[:,:,None]*k[:,None,:]
    return jnp.where(gamma[:,None,None]==0,w,candidate)

def scan_writes(w0,keys,values,gates):
    def cell(w,x):
        w=recurrence(w,*x)
        return w,w
    return jax.lax.scan(cell,w0,tuple(jnp.swapaxes(x,0,1) for x in (keys,values,gates)))

class SeqMemory(nnx.Module):
    def __init__(self,action_width,prefix_width,*,rngs,disable_vis_gate=False):
        self.w0=nnx.Param(jax.random.normal(rngs.params(),(64,64))*.02)
        self.current=nnx.Linear(FEATURE_DIM,128,rngs=rngs)
        self.pk=nnx.Linear(FEATURE_DIM,64,rngs=rngs)
        self.pv=nnx.Linear(FEATURE_DIM,64,rngs=rngs)
        self.pq=nnx.Linear(FEATURE_DIM,64,rngs=rngs)
        self.write_hidden=nnx.Linear(FEATURE_DIM,64,rngs=rngs)
        self.write_gate=nnx.Linear(64,1,bias_init=nnx.initializers.constant(1.),rngs=rngs)
        zero=nnx.initializers.zeros_init()
        self.out_adarms=nnx.Linear(192,action_width,kernel_init=zero,bias_init=zero,rngs=rngs)
        self.out_prefix=nnx.Linear(192,2*prefix_width,kernel_init=zero,bias_init=zero,rngs=rngs)
        self.prefix_width=prefix_width
        self.disable_vis_gate=disable_vis_gate

    def features(self,sequence):
        assert sequence['proprio'].shape[1:]==(8,17)
        return jnp.concatenate([sequence['proprio'],pooled_rgb(sequence['rgb'])],-1)

    def encode_writes(self,feat,*,offsets=None,temporal_grad_mask=None):
        key=self.pk(feat); value=self.pv(feat)
        logits=self.write_gate(nnx.swish(self.write_hidden(feat)))[...,0]
        if temporal_grad_mask is not None:
            mask=temporal_grad_mask
            key=jax.lax.stop_gradient(key)+(key-jax.lax.stop_gradient(key))*mask[...,None]
            value=jax.lax.stop_gradient(value)+(value-jax.lax.stop_gradient(value))*mask[...,None]
            logits=jax.lax.stop_gradient(logits)+(logits-jax.lax.stop_gradient(logits))*mask
        if offsets is not None:
            key+=offsets['pk']; value+=offsets['pv']; logits+=offsets['gate']
        return unit(key),unit(value),logits

    def scan(self,sequence,*,gate_override=None,offsets=None,temporal_grad_mask=None):
        feat=self.features(sequence)
        k,v,logits=self.encode_writes(feat,offsets=offsets,temporal_grad_mask=temporal_grad_mask)
        probability=jax.nn.sigmoid(logits)
        # Sigmoid never equals zero. A learned threshold gives exact write-freeze;
        # straight-through sigmoid derivatives preserve end-to-end learning.
        hard=jnp.where(probability<.5,0.,probability)
        gamma=probability+jax.lax.stop_gradient(hard-probability)
        if gate_override is not None:
            gamma=gate_override
        if self.disable_vis_gate:
            gamma=jnp.ones_like(probability)
        prior=jnp.broadcast_to(self.w0.value,(feat.shape[0],64,64))
        final,weights=scan_writes(prior,k,v,gamma)
        memory=nnx.swish(jnp.einsum('bij,bj->bi',final,unit(self.pq(feat[:,-1]))))
        current=nnx.swish(self.current(feat[:,-1]))
        pair=jnp.concatenate([current,memory],-1)
        ad=self.out_adarms(pair)
        prefix=self.out_prefix(pair).reshape(-1,2,self.prefix_width)
        return ad,prefix,dict(gamma_vis=gamma,vis_logits=logits,vis_probability=probability,
                              weights=jnp.swapaxes(weights,0,1),memory=memory,keys=k,values=v)

    def prefix_active(self):
        # Zero-valued but unmasked tokens change softmax normalization. Keep these
        # extra slots masked ONLY until either zero output projection first learns.
        return (jnp.any(self.out_adarms.kernel.value!=0) |
                jnp.any(self.out_adarms.bias.value!=0) |
                jnp.any(self.out_prefix.kernel.value!=0) |
                jnp.any(self.out_prefix.bias.value!=0))

@dataclasses.dataclass(frozen=True)
class GeneralSeqPhysTTTConfig(pi0_config.Pi0Config):
    pi05: bool=True
    action_horizon: int=20
    max_token_len: int=200
    discrete_state_input: bool=False
    disable_vis_gate: bool=False
    mode: str='seq'
    lambda_vis: float=.05

    def create(self,rng):
        return GeneralSeqPhysTTT(self,rngs=nnx.Rngs(rng))

class GeneralSeqPhysTTT(pi0.Pi0):
    def __init__(self,config,rngs):
        super().__init__(config,rngs=rngs)
        self.mode,self.lambda_vis=config.mode,config.lambda_vis
        if self.mode!='vanilla':
            self.seq=SeqMemory(self.action_in_proj.out_features,gemma.get_config(config.paligemma_variant).width,
                               rngs=rngs,disable_vis_gate=config.disable_vis_gate)

    def conditioned_prefix(self,observation,delta):
        tokens,mask,ar=super().embed_prefix(observation)
        if self.mode=='vanilla':
            return tokens,mask,ar
        tokens=jnp.concatenate([tokens,delta.astype(tokens.dtype)],1)
        valid=jnp.broadcast_to(self.seq.prefix_active(),(tokens.shape[0],2))
        return tokens,jnp.concatenate([mask,valid],1),jnp.concatenate([ar,jnp.array([False,False])])

    def flow(self,observation,x,time,ad,prefix):
        # Keep the original matrix shapes at step zero as well: even masked extra
        # tokens can alter bfloat16 kernel rounding. adaRMS still gets gradients.
        base_prefix=super().embed_prefix(observation)
        st,sm,sa,cond=super().embed_suffix(observation,x,time)
        def evaluate(active):
            pt,pm,pa=base_prefix
            if active:
                pt=jnp.concatenate([pt,prefix.astype(pt.dtype)],1)
                pm=jnp.concatenate([pm,jnp.ones((pt.shape[0],2),jnp.bool_)],1)
                pa=jnp.concatenate([pa,jnp.array([False,False])])
            masks=jnp.concatenate([pm,sm],1); ar=jnp.concatenate([pa,sa])
            (_,out),_=self.PaliGemma.llm([pt,st],mask=pi0.make_attn_mask(masks,ar),
                positions=jnp.cumsum(masks,1)-1,adarms_cond=[None,cond+ad.astype(cond.dtype)])
            return self.action_out_proj(out[:,-self.action_horizon:])
        return jax.lax.cond(self.seq.prefix_active(),lambda:evaluate(True),lambda:evaluate(False))

    def compute_loss(self,rng,observation,actions,*,sequence,labels,train=False,return_metrics=False,
                     gate_override=None,offsets=None,temporal_grad_mask=None):
        pr,nr,tr=jax.random.split(rng,3)
        # Keep supervised cutouts unchanged; both comparison arms use this preprocessing.
        observation=api.preprocess_observation(pr,observation,train=False)
        if self.mode=='vanilla':
            loss=super().compute_loss(rng,observation,actions,train=False).mean(-1)
            metrics=dict(loss=loss,loss_fm=loss,loss_vis=jnp.zeros_like(loss),
                         gamma_vis=jnp.ones_like(loss),freeze_fraction=jnp.zeros_like(loss))
        else:
            ad,prefix,trace=self.seq.scan(sequence,gate_override=gate_override,offsets=offsets,
                                         temporal_grad_mask=temporal_grad_mask)
            noise=jax.random.normal(nr,actions.shape)
            time=jax.random.beta(tr,1.5,1,actions.shape[:-2])*.999+.001
            x=time[:,None,None]*noise+(1-time[:,None,None])*actions
            prediction=self.flow(observation,x,time,ad,prefix)
            fm=jnp.mean(jnp.square(prediction-(noise-actions)),axis=(-2,-1))
            # Identical auxiliary head/loss in NoGate; only effective gamma changes.
            vis=optax.sigmoid_binary_cross_entropy(trace['vis_logits'],labels).mean(-1)
            loss=fm+self.lambda_vis*vis
            metrics=dict(loss=loss,loss_fm=fm,loss_vis=vis,gamma_vis=trace['gamma_vis'].mean(-1),
                         freeze_fraction=(trace['gamma_vis']==0).mean(-1))
        return (loss,metrics) if return_metrics else loss

    def sample_actions(self,rng,observation,*,sequence,num_steps=10,noise=None):
        if self.mode=='vanilla':
            return super().sample_actions(rng,observation,num_steps=num_steps,noise=noise)
        observation=api.preprocess_observation(None,observation,train=False)
        ad,prefix,_=self.seq.scan(sequence)
        pt,pm,pa=self.conditioned_prefix(observation,prefix)
        _,cache=self.PaliGemma.llm([pt,None],mask=pi0.make_attn_mask(pm,pa),positions=jnp.cumsum(pm,1)-1)
        b=observation.state.shape[0]
        if noise is None: noise=jax.random.normal(rng,(b,self.action_horizon,self.action_dim))
        def step(i,x):
            time=jnp.full((b,),1.-i/num_steps)
            st,sm,sa,cond=super(GeneralSeqPhysTTT,self).embed_suffix(observation,x,time)
            mask=jnp.concatenate([jnp.broadcast_to(pm[:,None],(b,sm.shape[1],pm.shape[1])),pi0.make_attn_mask(sm,sa)],-1)
            (_,out),_=self.PaliGemma.llm([None,st],mask=mask,kv_cache=cache,
                positions=jnp.sum(pm,1)[:,None]+jnp.cumsum(sm,1)-1,adarms_cond=[None,cond+ad.astype(cond.dtype)])
            return x-self.action_out_proj(out[:,-self.action_horizon:])/num_steps
        return jax.lax.fori_loop(0,num_steps,step,noise)

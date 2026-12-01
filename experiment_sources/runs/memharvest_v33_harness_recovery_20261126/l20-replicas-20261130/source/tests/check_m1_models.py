"""Real JAX/NNX lightweight model tests; run in the existing OpenPI Python 3.11 env on CPU."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from threading import Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import jax
import jax.numpy as jnp
from flax import nnx

SOURCE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SOURCE/'runtime'))
import pi05_policy as policy
from mechanistic import install, shuffled_weight


def fixture():
    rng=np.random.default_rng(5)
    state=rng.normal(0,.2,(1,4,32)).astype('f')
    state[:,:,12]=1.
    state[:,:,27:29]=.3
    return dict(state=jnp.asarray(state),proprio=jnp.asarray(rng.normal(0,.2,(1,4,23)).astype('f')),
                visual=jnp.asarray(rng.normal(0,.2,(1,4,96)).astype('f')),observed=jnp.ones((1,4)))


def seq_model(**flags):
    module=policy.load_training_module('seq_physttt_v2')
    install(module,'seq_physttt_v2',**flags)
    model=module.SeqMemory(32,64,rngs=nnx.Rngs(7))
    model.out_adarms.kernel.value=jax.random.normal(jax.random.key(20),model.out_adarms.kernel.shape)*.01
    model.out_prefix.kernel.value=jax.random.normal(jax.random.key(21),model.out_prefix.kernel.shape)*.01
    if flags.get('shuffle_w'):
        model.cf_donor=nnx.Variable(jnp.zeros((1,64,64)))
        model.cf_has_donor=nnx.Variable(jnp.array(False))
    return module,model


def phys_model(**flags):
    module=policy.load_training_module('physttt')
    original=module.PhysTTTPi0
    install(module,'physttt',**flags)
    class Adapter(module.PhysTTTPi0):
        def __init__(self):
            pass
    model=Adapter()
    rngs=nnx.Rngs(7)
    model.rel_enc=nnx.Linear(80,128,rngs=rngs)
    for key in ('ttt_q','ttt_k','ttt_v','ttt_w0','ttt_phase_proj'):
        setattr(model,key,nnx.Linear(128,128,rngs=rngs))
    model.ttt_out_adarms=nnx.Linear(256,32,rngs=rngs)
    if flags.get('shuffle_w'):
        model.cf_donor=nnx.Variable(jnp.zeros((1,128,128)))
        model.cf_has_donor=nnx.Variable(jnp.array(False))
    return model,original


def runtime():
    module,model=seq_model()
    p=policy.Pi05LocalPolicy.__new__(policy.Pi05LocalPolicy)
    p.use_seq_physttt=p.use_seq_physttt_v2=True
    p.cf_shuffle_w=False
    p._session_buffers={}
    p._seq_module=module
    p._memory_lock=Lock()
    p._jnp=jnp
    p.model=model
    p.stats=policy.QuantileStats(np.zeros(8),np.ones(8),np.zeros(8),np.ones(8))
    p.geo_stats=dict(center_mean=[0,0,0],center_std=[1,1,1],radius_mean=.03,radius_std=.005)
    @nnx.jit
    def sample(model,key,obs,sequence,steps):
        _,memory,checks,_=model.scan(sequence)
        ad,_=model.inject(memory,checks,sequence['state'][:,-1])
        return jnp.broadcast_to(ad[:,None,:],(1,20,32)),sequence,checks
    p._sample_v2=sample
    return p


class SeqTests(unittest.TestCase):
    def test_real_scan_forward_and_jit(self):
        _,m=seq_model()
        run=nnx.jit(lambda m,s:m.scan(s))
        w,read,c,trace=run(m,fixture())
        self.assertEqual(w.shape,(1,64,64))
        self.assertEqual(read.shape,(1,64))
        self.assertEqual(trace['weights'].shape,(1,4,64,64))
        self.assertTrue(np.isfinite(w).all())
        self.assertGreater(float(c['delta_w_norm'][0]),0.)

    def test_real_model_sample_actions_with_light_backbone(self):
        module,memory=seq_model()
        class Tiny(module.SeqPhysTTTPi0):
            def __init__(self):
                self.seq=memory
                self.action_dim=32
                self.action_horizon=20
                self.action_out_proj=nnx.Linear(32,32,rngs=nnx.Rngs(8))
                def llm(tokens, **kwargs):
                    if tokens[1] is None:
                        return tokens, None
                    return [None,tokens[1]+kwargs['adarms_cond'][1][:,None,:]], None
                self.PaliGemma=SimpleNamespace(llm=llm)
            def conditioned_prefix(self, observation, prefix):
                return prefix,jnp.ones(prefix.shape[:2],bool),jnp.zeros(prefix.shape[1],bool)
        def suffix(self, obs, actions, time):
            return jnp.zeros((1,20,32)),jnp.ones((1,20),bool),jnp.zeros(20,bool),jnp.zeros((1,32))
        model=Tiny()
        obs=SimpleNamespace(state=fixture()['state'][:,-1])
        with patch.object(module.api,'preprocess_observation',side_effect=lambda _,obs,**kw:obs), \
             patch.object(module.PhysTTTPi0,'embed_suffix',suffix):
            actions,sequence,checks=model.sample_actions(jax.random.key(0),obs,
                sequence=fixture(),num_steps=2,return_state=True)
        self.assertEqual(actions.shape,(1,20,32))
        self.assertEqual(sequence['state'].shape,(1,4,32))
        self.assertTrue(np.isfinite(actions).all())
        np.testing.assert_array_equal(actions[:,:,8:],0)
        self.assertEqual(checks['gamma_vis'].shape,(1,4))

    def test_eta_zero_static_prior(self):
        _,m=seq_model(eta_zero=True)
        w,_,c,trace=m.scan(fixture())
        np.testing.assert_array_equal(w,m.prior(1))
        self.assertEqual(float(c['delta_w_norm'][0]),0.)
        for i in range(4):
            np.testing.assert_array_equal(trace['weights'][:,i],m.prior(1))

    def test_force_write_breaks_occluded_freeze(self):
        s=fixture(); s['observed']=jnp.zeros((1,4))
        _,base=seq_model(); _,forced=seq_model(force_write=True)
        w,_,c,_=base.scan(s); changed,_,fc,_=forced.scan(s)
        np.testing.assert_array_equal(w,base.prior(1))
        np.testing.assert_array_equal(fc['gamma_vis'],jnp.ones((1,4)))
        self.assertGreater(float(jnp.linalg.norm(changed-w)),0.)

    def test_shuffle_changes_read_and_heads_using_other_session_weight(self):
        _,base=seq_model(); _,changed=seq_model(shuffle_w=True)
        s=fixture()
        w,read,c,_=base.scan(s)
        donor=w*2.+.13
        changed.cf_donor.value=donor
        changed.cf_has_donor.value=jnp.array(True)
        actual,read2,c2,_=changed.scan(s)
        np.testing.assert_array_equal(actual,jnp.roll(jnp.roll(donor,1,-2),7,-1))
        self.assertGreater(float(jnp.linalg.norm(read2-read)),0.)
        self.assertNotEqual(float(c['p_safe_close'][0]),float(c2['p_safe_close'][0]))
        self.assertGreater(float(jnp.linalg.norm(base.inject(read,c,s['state'][:,-1])[0]-
                                               changed.inject(read2,c2,s['state'][:,-1])[0])),0.)

    def test_window_l4_padding_isolation_reset_and_forward(self):
        p=runtime(); seq=fixture()
        for i in range(7):
            frame={k:np.asarray(v[:,i%4]).copy() for k,v in seq.items()}
            frame['state']+=np.float32(i*.001)
            result=p._predict_v2(None,None,frame,1,'a',i==0)
            self.assertEqual(result['actions'].shape,(20,8))
            self.assertEqual(len(p._session_buffers['a'].frames),4)
        first={k:np.asarray(v[:,0]) for k,v in seq.items()}
        a=[f['state'].copy() for f in p._session_buffers['a'].frames]
        p._predict_v2(None,None,first,1,'b',True)
        for x,y in zip(a,p._session_buffers['a'].frames):
            np.testing.assert_array_equal(x,y['state'])
        reset=p._predict_v2(None,None,first,1,'a',True)
        independent=p._predict_v2(None,None,first,1,'b',True)
        np.testing.assert_array_equal(reset['actions'],independent['actions'])
        for f in p._session_buffers['a'].frames:
            np.testing.assert_array_equal(f['state'],first['state'])

    def test_invalid_inference_rolls_back_window(self):
        p=runtime(); frame={k:np.asarray(v[:,0]) for k,v in fixture().items()}
        p._predict_v2(None,None,frame,1,'a',True)
        saved=p._session_buffers['a'].frames[:]
        with patch.object(p,'_sample_v2',side_effect=ValueError('bad output')):
            with self.assertRaises(ValueError):
                p._predict_v2(None,None,frame,1,'a',False)
        self.assertEqual([id(f) for f in saved],[id(f) for f in p._session_buffers['a'].frames])

    def test_v2_encoder_preserves_a5_geometry_and_masks_only_missing(self):
        p=runtime()
        raw=np.arange(8,dtype=np.float32)*.1
        fields=dict(prev_state_8=None,target_center_m=[.1,-.1,.7],target_radius_m=.03,
                    neighbors=[],is_occluded=False)
        image=np.zeros((256,256,3),np.float32)
        frame=p._encode_seq_frame(raw,raw,fields,'S',image,image)
        expected,_=p._seq_module.encode_frame(raw,raw,raw,
            dict(center_m=fields['target_center_m'],radius_m=.03,neighbors=[]),'S',p.geo_stats)
        np.testing.assert_array_equal(frame['state'][0],expected)
        for updates in (dict(is_occluded=True),dict(target_center_m=None)):
            f=p._encode_seq_frame(raw,raw,fields|updates,'S',image,image)
            np.testing.assert_array_equal(f['state'][0,p._seq_module.ANCHOR_CHANNELS],0)
            self.assertEqual(float(f['observed'][0]),0.)

    def test_cross_session_donor_never_uses_own_weights(self):
        p=runtime(); p.cf_shuffle_w=True; p.model=SimpleNamespace(seq=SimpleNamespace(
            cf_donor=SimpleNamespace(value=None),cf_has_donor=SimpleNamespace(value=None)))
        p._cf_session_weights={'b':np.ones((1,64,64)), 'a':np.full((1,64,64),9.)}
        p._prepare_donor('a',False)
        np.testing.assert_array_equal(p.model.seq.cf_donor.value,1.)
        p._prepare_donor('b',True)
        np.testing.assert_array_equal(p.model.seq.cf_donor.value,9.)
        self.assertNotIn('b',p._cf_session_weights)


class PhysTests(unittest.TestCase):
    def test_default_matches_original_analytical_read(self):
        m,original=phys_model()
        obs=SimpleNamespace(state=fixture()['state'][:,-1])
        np.testing.assert_array_equal(m._physttt_adarms_residual(obs),
            original._physttt_adarms_residual(m,obs))

    def test_eta_zero_removes_update_and_changes_output(self):
        base,_=phys_model(); zero,_=phys_model(eta_zero=True)
        obs=SimpleNamespace(state=fixture()['state'][:,-1])
        a,c=base.fast_weight_read(obs); b,z=zero.fast_weight_read(obs)
        self.assertEqual(float(z['delta_w_norm'][0]),0.)
        self.assertGreater(float(c['delta_w_norm'][0]),0.)
        self.assertGreater(float(jnp.linalg.norm(a-b)),0.)

    def test_force_write_overrides_gate_and_changes_update(self):
        base,_=phys_model(); force,_=phys_model(force_write=True)
        obs=SimpleNamespace(state=fixture()['state'][:,-1].at[:,27].set(0.))
        _,a=base.fast_weight_read(obs); _,b=force.fast_weight_read(obs)
        self.assertEqual(float(a['delta_w_norm'][0]),0.)
        self.assertEqual(float(b['gamma_vis'][0]),1.)
        self.assertGreater(float(b['delta_w_norm'][0]),0.)

    def test_shuffle_substitutes_donor_and_changes_output(self):
        base,_=phys_model(); shuffled,_=phys_model(shuffle_w=True)
        obs=SimpleNamespace(state=fixture()['state'][:,-1])
        a,c=base.fast_weight_read(obs)
        donor=c['_fast_weights']+.2
        shuffled.cf_donor.value=donor
        shuffled.cf_has_donor.value=jnp.array(True)
        b,d=shuffled.fast_weight_read(obs)
        np.testing.assert_array_equal(d['_fast_weights'],shuffled_weight(donor,donor,jnp.array(True)))
        self.assertGreater(float(jnp.linalg.norm(a-b)),0.)


if __name__=='__main__':
    unittest.main()

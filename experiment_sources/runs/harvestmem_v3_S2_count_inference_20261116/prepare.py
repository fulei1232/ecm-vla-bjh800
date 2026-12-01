import datetime
import hashlib
import json
from pathlib import Path
ROOT=Path('/media/fulei/fuleivla/ecm_vla')
OLD=ROOT/'runs/harvestmem_v3_S2_count_absolute_20261116'
RUN=ROOT/'runs/harvestmem_v3_S2_count_inference_20261116'

def main():
    server=(OLD/'serve_seeded.py').read_text()
    needle='    factory = entry.create_policy\n'
    injection='''    mode=os.environ['COUNT_NUMERICS']
    assert mode in ('stored_precision','steps40','stored_precision_steps40','fixed_noise')
    print('Numerical inference mode:',mode,flush=True)
    if mode in ('stored_precision','stored_precision_steps40'):
        original_restore=entry._policy_config._model.restore_params
        def restore(*args,**kwargs):
            kwargs['dtype']=None  # Match checkpoint/training dtypes; frozen vision remains bf16.
            params=original_restore(*args,**kwargs)
            import jax
            from collections import Counter
            print('Restored parameter dtypes:',dict(Counter(str(x.dtype) for x in jax.tree.leaves(params))),flush=True)
            return params
        entry._policy_config._model.restore_params=restore
'''
    assert server.count(needle)==1;server=server.replace(needle,needle+injection)
    needle="        state = {'memory': 'uniform', 'trace': None}\n"
    injection='''        if mode in ('steps40','stored_precision_steps40'):
            policy._sample_kwargs['num_steps']=40
        if mode=='fixed_noise':
            import jax
            original_infer=policy.infer
            def infer(obs):
                # Reuse the episode's sampling latent, without resetting observations/history.
                policy._rng=jax.random.key(policy._seed)
                return original_infer(obs)
            policy.infer=infer
'''
    assert server.count(needle)==1;server=server.replace(needle,injection+needle)
    compile(server,'serve_seeded.py','exec');(RUN/'serve_seeded.py').write_text(server)
    settings={'policy_seeds':[7,17,37,47,67,77],
        'modes':['stored_precision','steps40','stored_precision_steps40','fixed_noise'],
        'checkpoint':str(OLD/'ckpt/mme_vla_suite/k0_count_absolute/399'),
        'action_chunk':8,'scene_seed':4100000,'scene_or_termination_changed':False,
        'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    (RUN/'predeclared.json').write_text(json.dumps(settings,indent=2))
    files=list(json.loads((OLD/'source_hashes.json').read_text()))
    files+=[str(RUN/'serve_seeded.py'),str(RUN/'predeclared.json'),str(RUN/'compare.py')]
    (RUN/'source_hashes.json').write_text(json.dumps({p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files},indent=2))
    print(json.dumps(settings),flush=True)

if __name__=='__main__':main()

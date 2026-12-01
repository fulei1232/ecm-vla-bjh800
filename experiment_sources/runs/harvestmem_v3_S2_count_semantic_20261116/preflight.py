import dataclasses,hashlib,json
import numpy as np
from count_extension import *
from openpi.training.data_loader import transform_dataset
from mme_vla_suite.training import dataloader

def main():
 report={}
 for arm in ['control','count_aux']:
  spec=json.loads((RUN/f'{arm}.json').read_text());cfg=make_config(spec);dc=cfg.data.create(cfg.assets_dirs,cfg.model)
  ds=CountDataset(spec['dataset'],dc,get_history_config(cfg.model.history_config),20)
  transformed=transform_dataset(ds,dc)
  paired=next(i for i,x in enumerate(ds.rows) if x['phase']==4)
  raw=ds[paired];out=transformed[paired]
  assert out['count_target']==raw['count_target'] and out['state'].shape==(32,)
  assert raw['state'].shape==(8,) and 'count' not in raw['prompt'].lower() or 'do not count windfalls' in raw['prompt'].lower()
  # Direct proof that changing supervised labels cannot alter action input tensors or tokenization.
  changed={**raw,'count_target':np.int32((int(raw['count_target'])+1)%3),'phase_target':np.int32(3)}
  import openpi.transforms as tr
  seq=[*dc.repack_transforms.inputs,*dc.data_transforms.inputs,tr.Normalize(dc.norm_stats,use_quantiles=dc.use_quantile_norm),*dc.model_transforms.inputs]
  a=tr.compose(seq)(raw);b=tr.compose(seq)(changed)
  for key in ['count_target','phase_target']:a.pop(key);b.pop(key)
  assert all(np.array_equal(x,y) for x,y in zip(jax.tree.leaves(a),jax.tree.leaves(b)))
  install_training_loader()
  loader=dataloader.create_data_loader(spec['dataset'],dc,cfg.model.history_config,20,4,shuffle=True,num_workers=2,num_batches=1,seed=42)
  obs,actions=next(iter(loader));assert isinstance(obs,CountObservation);assert actions.shape==(4,20,32)
  assert obs.count_target.shape==(4,) and set(np.asarray(obs.count_target).tolist()) <= {0,1,2}
  report[arm]={'real_spawn_workers':2,'labels':np.asarray(obs.count_target).tolist(),'phases':np.asarray(obs.phase_target).tolist(),'label_input_isolation_passed':True,'observed_state_dim':int(obs.state.shape[-1]),'memory_shape':list(obs.static_image_emb.shape),'rows':len(ds),'same_manifest_sha256':hashlib.sha256((RUN/'sample_manifest.json').read_bytes()).hexdigest()}
  print(arm,report[arm],flush=True)
 assert report['control']['labels']==report['count_aux']['labels']
 (RUN/'preflight.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()

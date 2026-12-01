"""Independent causal count reader. It contains no actor parameters or absolute clock input."""
import json
import numpy as np
import torch
from torch import nn
from settings import R

class SideCount(nn.Module):
 def __init__(self):
  super().__init__()
  # Keep training, offline evaluation and live streaming on the same FP32 math path.
  torch.backends.cuda.matmul.allow_tf32=False
  torch.backends.cudnn.allow_tf32=False
  self.visual=nn.Sequential(nn.LayerNorm(2048,elementwise_affine=False),nn.Linear(2048,32),nn.GELU())
  self.frame=nn.Sequential(nn.Linear(16*32+16,128),nn.GELU())
  self.sequence=nn.GRU(128,128,batch_first=True)
  self.readout=nn.Linear(128,3)
 def forward(self,features,states,hidden=None,previous_state=None):
  if previous_state is None:previous_state=states[:,0]
  delta=states-torch.cat([previous_state[:,None],states[:,:-1]],dim=1)
  visual=self.visual(features).flatten(2)
  sequence=self.frame(torch.cat([visual,states,delta],dim=-1))
  output,hidden=self.sequence(sequence,hidden)
  return self.readout(output),hidden,states[:,-1]

def normalize(states):
 norm=json.loads((R/'normalization.json').read_text())
 q01=np.asarray(norm['q01'],np.float32)[:8];q99=np.asarray(norm['q99'],np.float32)[:8]
 return ((np.asarray(states,np.float32)-q01)/(q99-q01+1e-6)*2.-1.).astype(np.float32)

def repeat_indices(static,variant):
 n=len(static);repeats=np.ones(n,np.int32)
 if variant:
  rng=np.random.default_rng(int(variant))
  for start in range(0,n,16):repeats[start:start+16]=np.where(static[start:start+16],int(rng.integers(2,7)),1)
 ids=np.repeat(np.arange(n),repeats);last=np.cumsum(repeats)-1
 assert np.array_equal(ids[last],np.arange(n))
 return ids,last

def load_episode(name):
 p=R/'data'/name
 return {'name':name,'metadata':json.loads((p/'metadata.json').read_text()),'features':np.load(p/'features.npy',mmap_mode='r'),
         'states':normalize(np.load(p/'states.npy')),'counts':np.load(p/'counts.npy').astype(np.int64),
         'ready':np.load(p/'ready.npy').astype(bool),'static':np.load(p/'static.npy').astype(bool)}

@torch.inference_mode()
def predict_sequence(model,features,states,device,chunk=256):
 # Chunking bounds evaluation memory and matches the streaming recurrence mathematically.
 hidden=previous=None;output=[]
 for start in range(0,len(states),chunk):
  feat=torch.as_tensor(np.array(features[start:start+chunk]),device=device,dtype=torch.float32)[None]
  state=torch.as_tensor(states[start:start+chunk],device=device,dtype=torch.float32)[None]
  logits,hidden,previous=model(feat,state,hidden,previous)
  output.append(logits[0].softmax(-1).cpu().numpy())
 return np.concatenate(output)

def evaluate_episode(model,episode,variant,device,return_arrays=False):
 ids,last=repeat_indices(episode['static'],variant)
 probs=predict_sequence(model,episode['features'][ids],episode['states'][ids],device)[last]
 prediction=probs.argmax(-1);counts=episode['counts'];queries=np.arange(30,len(counts),4)
 ready=queries[episode['ready'][queries]]
 recalls=[float(np.mean(prediction[queries[counts[queries]==k]]==k)) for k in range(3) if np.any(counts[queries]==k)]
 result={'name':episode['name'],'variant':variant,'queries':len(queries),'query_accuracy':float(np.mean(prediction[queries]==counts[queries])),
         'minimum_class_recall':min(recalls),'ready_queries':len(ready),'ready_accuracy':float(np.mean(prediction[ready]==counts[ready])) if len(ready) else None,
         'no_fruit_false_positive_queries':int(np.sum(prediction[queries]!=0)) if np.max(counts)==0 else None,
         'frame_accuracy':float(np.mean(prediction==counts)),
         'confusion':[[int(np.sum((counts[queries]==a)&(prediction[queries]==b))) for b in range(3)] for a in range(3)]}
 if return_arrays:result.update(probabilities=probs.tolist(),predictions=prediction.tolist(),true_counts=counts.tolist())
 return result

def count_gate(rows):
 checks={'query_accuracy':all(x['query_accuracy']>=.95 for x in rows),
         'per_class_recall':all(x['minimum_class_recall']>=.9 for x in rows),
         'decision_counts':all(x['ready_accuracy'] is None or x['ready_accuracy']>=.95 for x in rows),
         'never_count_an_ungrasped_episode':all(x['no_fruit_false_positive_queries'] in (None,0) for x in rows)}
 return {'passed':all(checks.values()),'checks':checks}

def self_check(device):
 torch.manual_seed(42);model=SideCount().to(device).eval();features=torch.randn(2,13,16,2048,device=device);states=torch.randn(2,13,8,device=device)
 with torch.inference_mode():
  whole=model(features,states)[0];prefix=model(features[:,:7],states[:,:7])[0]
  hidden=previous=None;chunks=[]
  for start in range(0,13,4):
   logits,hidden,previous=model(features[:,start:start+4],states[:,start:start+4],hidden,previous);chunks.append(logits)
  error=float((whole-torch.cat(chunks,1)).abs().max());assert error<3e-5,error
  assert float((prefix-whole[:,:7]).abs().max())<3e-5,'future leakage'
  assert set(dict(model.named_parameters())).isdisjoint({'actor','mem_encoder','PaliGemma'})
 return {'streaming_max_error':error,'causal_prefix_matches':True,'parameters':sum(p.numel() for p in model.parameters()),'inputs':['frozen_visual_features','observed_joint_and_gripper_states']}

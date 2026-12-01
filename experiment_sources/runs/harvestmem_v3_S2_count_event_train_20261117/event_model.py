"""Learned event recognition and a separate write-on-event count register."""
import json
import numpy as np
import torch
from torch import nn
from side_count import normalize,load_episode,repeat_indices,count_gate

class EventReader(nn.Module):
 def __init__(self):
  super().__init__();torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
  self.visual=nn.Sequential(nn.LayerNorm(2048,elementwise_affine=False),nn.Linear(2048,32),nn.GELU())
  self.frame=nn.Sequential(nn.Linear(16*32*2+16,128),nn.GELU())
  self.sequence=nn.GRU(128,128,batch_first=True);self.readout=nn.Linear(128,3)
 def forward(self,features,states,hidden=None,previous_state=None,previous_visual=None):
  visual=self.visual(features).flatten(2)
  if previous_state is None:previous_state=states[:,0]
  if previous_visual is None:previous_visual=visual[:,0]
  dq=states-torch.cat([previous_state[:,None],states[:,:-1]],1)
  dv=visual-torch.cat([previous_visual[:,None],visual[:,:-1]],1)
  x=self.frame(torch.cat([visual,dv,states,dq],-1));out,hidden=self.sequence(x,hidden)
  return self.readout(out),hidden,states[:,-1],visual[:,-1]

def event_targets(counts):
 counts=np.asarray(counts,np.int64);delta=np.diff(counts,prepend=0)
 assert np.all(np.isin(delta,[-1,0,1]))
 return np.where(delta==1,1,np.where(delta==-1,2,0)).astype(np.int64)

class EventCounter:
 """No target N, clock, oracle or total-count classifier enters this register."""
 def __init__(self,threshold=.5):self.threshold=float(threshold);self.reset()
 def reset(self):
  self.count=0;self.armed=False;self.was_closed=False;self.remove_latched=False;self.uncertain=False
 def step(self,probabilities,gripper):
  p=np.asarray(probabilities);closed=float(gripper)<=.03
  if closed and not self.was_closed:self.armed=True
  self.was_closed=closed
  if p[0]>=.8:self.remove_latched=False
  delta=0;kind=int(p.argmax())
  if kind==1 and p[1]>=self.threshold and self.armed and float(gripper)>=.035:
   self.count+=1;self.armed=False;delta=1
  elif kind==2 and p[2]>=self.threshold and not self.remove_latched:
   # The arithmetic supports physical removal; its recognition lacks examples in this corpus.
   self.remove_latched=True;self.uncertain=True
   if self.count>0:self.count-=1;delta=-1
  return self.count,delta

def decode(probabilities,raw_states,threshold=.5):
 counter=EventCounter(threshold);counts=[];writes=[]
 for i,(p,q) in enumerate(zip(probabilities,raw_states)):
  c,delta=counter.step(p,q[7]);counts.append(c)
  if delta:writes.append({'expanded_t':i,'delta':delta,'count_after':c,'event_probability':float(p[1 if delta>0 else 2])})
 return np.asarray(counts),writes

@torch.inference_mode()
def predict(model,features,states,device,chunk=128):
 hidden=previous_state=previous_visual=None;out=[]
 for start in range(0,len(states),chunk):
  f=torch.as_tensor(np.array(features[start:start+chunk]),device=device,dtype=torch.float32)[None]
  q=torch.as_tensor(states[start:start+chunk],device=device,dtype=torch.float32)[None]
  logits,hidden,previous_state,previous_visual=model(f,q,hidden,previous_state,previous_visual);out.append(logits[0].softmax(-1).cpu().numpy())
 return np.concatenate(out)

def compare_events(writes,counts,source_ids):
 truth=[{'t':int(t),'delta':int(counts[t]-counts[t-1])} for t in np.flatnonzero(np.diff(counts))+1]
 predicted=[{**w,'source_t':int(source_ids[w['expanded_t']])} for w in writes]
 unused=set(range(len(truth)));matches=[];false=[]
 for w in predicted:
  candidates=[j for j in unused if truth[j]['delta']==w['delta'] and 0<=w['source_t']-truth[j]['t']<=4]
  if candidates:
   j=min(candidates,key=lambda j:w['source_t']-truth[j]['t']);unused.remove(j);matches.append({'true':truth[j],'predicted':w,'latency':w['source_t']-truth[j]['t']})
  else:false.append(w)
 return {'true_events':truth,'predicted_events':predicted,'matches':matches,'missed':[truth[j] for j in sorted(unused)],'false_or_early_or_duplicate':false,'passed':not unused and not false}

def metrics(ep,variant,probabilities,ids,last,threshold,arrays=False):
 from settings import R
 raw=np.load(R/'data'/ep['name']/'states.npy');expanded,writes=decode(probabilities,raw[ids],threshold);prediction=expanded[last];counts=ep['counts'];queries=np.arange(30,len(counts),4);ready=queries[ep['ready'][queries]]
 recall=[float(np.mean(prediction[queries[counts[queries]==k]]==k)) for k in np.unique(counts[queries])]
 events=compare_events(writes,counts,ids)
 row={'name':ep['name'],'variant':variant,'threshold':threshold,'queries':len(queries),'query_accuracy':float(np.mean(prediction[queries]==counts[queries])),
 'minimum_class_recall':min(recall),'ready_queries':len(ready),'ready_accuracy':float(np.mean(prediction[ready]==counts[ready])) if len(ready) else None,
 'no_fruit_false_positive_queries':int(np.sum(prediction[queries]!=0)) if counts.max()==0 else None,'frame_accuracy':float(np.mean(prediction==counts)),
 'confusion':[[int(np.sum((counts[queries]==a)&(prediction[queries]==b))) for b in range(4)] for a in range(3)],'event_audit':events,
 'spurious_count_decreases':int(np.sum((np.diff(prediction)<0)&(np.diff(counts)>=0))),'max_predicted_count':int(prediction.max())}
 if arrays:row.update(predictions=prediction.tolist(),true_counts=counts.tolist(),event_probabilities=probabilities[last].tolist(),all_expanded_writes=writes)
 return row

def gate(rows,pairs=None):
 out=count_gate(rows);out['checks']['one_write_per_true_event_no_early_or_false']=all(x['event_audit']['passed'] for x in rows)
 out['checks']['no_spurious_count_decrease']=all(x['spurious_count_decreases']==0 for x in rows)
 if pairs is not None:out['checks']['matched_history_pairs']=bool(pairs) and all(x['prediction']==x['count'] for x in pairs)
 out['passed']=all(out['checks'].values());return out

def self_check(device='cpu'):
 torch.manual_seed(42);m=EventReader().to(device).eval();f=torch.randn(2,17,16,2048,device=device);q=torch.randn(2,17,8,device=device)
 with torch.inference_mode():
  full=m(f,q)[0];prefix=m(f[:,:9],q[:,:9])[0];h=ps=pv=None;chunks=[]
  for t in range(0,17,4):
   log,h,ps,pv=m(f[:,t:t+4],q[:,t:t+4],h,ps,pv);chunks.append(log)
  error=float((full-torch.cat(chunks,1)).abs().max());assert error<3e-5
  assert float((full[:,:9]-prefix).abs().max())<3e-5
 c=EventCounter();hold=[1.,0.,0.];add=[0.,1.,0.];remove=[0.,0.,1.]
 for expected in [1,2,3]:
  c.step(hold,.01)
  for _ in range(100):c.step(add,.04)
  assert c.count==expected
 for _ in range(200):c.step(hold,.04)
 assert c.count==3
 for _ in range(100):c.step(remove,.04)
 assert c.count==2
 c.reset();assert c.count==0 and not c.armed
 y=np.array([0,0,1,1,1,2,2]);ids,last=repeat_indices(np.ones(len(y),bool),11);target=event_targets(y[ids]);assert np.sum(target==1)==2
 return {'streaming_max_error':error,'causal_prefix_matches':True,'duplicate_positive_packets_written_once':True,'counter_supports_count_above_target2':True,'signed_remove_not_running_max':True,'reset_clears_count':True,'augmented_event_targets_not_duplicated':True,'parameters':sum(x.numel() for x in m.parameters())}

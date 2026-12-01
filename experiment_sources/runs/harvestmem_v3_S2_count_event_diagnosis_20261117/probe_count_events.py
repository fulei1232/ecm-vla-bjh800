"""CPU-only, fixed-checkpoint diagnosis. No optimizer, collection, actor loading or model writes."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from settings import R,OLD,EPISODES
from side_count import SideCount,load_episode
D=R.parent/'harvestmem_v3_S2_count_event_diagnosis_20261117'
REST=np.asarray([-1.7306,-.5484,-.0061,2.0666,-.181,.0534,-1.3933])

def digest(model):return hashlib.sha256(b''.join(x.detach().numpy().tobytes() for x in model.state_dict().values())).hexdigest()
@torch.inference_mode()
def run(model,features,states,hidden=None,previous=None):
 output=[];hs=[]
 for start in range(0,len(states),128):
  f=torch.as_tensor(np.array(features[start:start+128]),dtype=torch.float32)[None];q=torch.as_tensor(states[start:start+128],dtype=torch.float32)[None]
  if previous is None:previous=q[:,0]
  delta=q-torch.cat([previous[:,None],q[:,:-1]],1)
  v=model.visual(f).flatten(2);x=model.frame(torch.cat([v,q,delta],-1));h,hidden=model.sequence(x,hidden)
  output.append(model.readout(h)[0].softmax(-1).numpy());hs.append(h[0].numpy());previous=q[:,-1]
 return np.concatenate(output),np.concatenate(hs)

def summarize(p):
 pred=p.argmax(-1);return {'first':int(pred[0]),'last':int(pred[-1]),'histogram':np.bincount(pred,minlength=3).tolist(),'first_non2':next((i for i,x in enumerate(pred) if x!=2),None),'changes':[{'i':int(i),'from':int(pred[i-1]),'to':int(pred[i])} for i in np.flatnonzero(np.diff(pred))+1],'probabilities':p.tolist()}

def main():
 torch.set_num_threads(4);D.mkdir(exist_ok=True);selected=json.loads((R/'selected_count.json').read_text());model=SideCount().eval();model.load_state_dict(torch.load(selected['checkpoint'],map_location='cpu',weights_only=True)['model']);before=digest(model)
 cache={};coverage=[];event_rows=[];model_rows=[]
 for name in EPISODES:
  ep=load_episode(name);rawq=np.load(R/'data'/name/'states.npy');y=ep['counts'];p,h=run(model,ep['features'],ep['states']);cache[name]=(ep,p,h)
  diff=np.max(abs(np.diff(rawq[:,:7],axis=0,prepend=rawq[:1,:7])),1);rest=np.max(abs(rawq[:,:7]-REST),1)
  coverage.append({'name':name,'split':ep['metadata']['split'],'frames':len(y),'events_up':int((np.diff(y)>0).sum()),'events_down':int((np.diff(y)<0).sum()),'per_count':{str(k):{'frames':int((y==k).sum()),'rest_error_above_0_2':int(((y==k)&(rest>.2)).sum()),'moving_more_than_0_01_rad_per_frame':int(((y==k)&(diff>.01)).sum()),'max_rest_error_rad':float(rest[y==k].max()) if np.any(y==k) else None} for k in range(3)}})
  for t in np.flatnonzero(np.diff(y)>0)+1:
   prior=int(y[t-1]);new=int(y[t]);window=range(max(0,t-12),min(len(y),t+13));event_rows.append({'name':name,'split':ep['metadata']['split'],'t':int(t),'old':prior,'new':new,'predictions':[{ 't':j,'actual':int(y[j]),'pred':int(p[j].argmax()),'p':p[j].tolist()} for j in window]})
  if ep['metadata']['split']=='test':
   old=json.loads((R/f'count_predictions/{name}_v0.json').read_text());model_rows.append({'name':name,'cached_live_prediction_match':bool(np.array_equal(np.asarray(old['predictions']),p.argmax(-1))),'max_probability_error':float(abs(np.asarray(old['probabilities'])-p).max())})
 print('native_complete',flush=True)
 ep,p,h=cache['test_overpick1197'];anchor=410;suffix=len(ep['states'])-anchor-1;f=np.array(ep['features'][anchor+1:]);q=ep['states'][anchor+1:];hidden=torch.from_numpy(h[anchor].copy())[None,None];previous=torch.from_numpy(ep['states'][anchor].copy())[None]
 hold=[]
 for mode in ['native','freeze_visual','freeze_state','freeze_both']:
  ff=np.repeat(np.asarray(ep['features'][anchor])[None],suffix,axis=0) if mode in ['freeze_visual','freeze_both'] else f
  ss=np.repeat(ep['states'][anchor:anchor+1],suffix,axis=0) if mode in ['freeze_state','freeze_both'] else q
  prob,hh=run(model,ff,ss,hidden.clone(),previous.clone());hold.append({'mode':mode,'anchor':anchor,'actual_count_entire_suffix':2,**summarize(prob)})
 # If no new observation is supplied, the readout of the same hidden state is constant by definition.
 graft=[];target=cache['expert_232'];donor=cache['expert_221']
 for label,td,tt in [(1,175,174),(2,320,320)]:
  for mode in ['native232_suffix','repeat232_boundary','repeat221_boundary']:
   if mode=='native232_suffix':ff=np.array(target[0]['features'][tt+1:tt+33]);ss=target[0]['states'][tt+1:tt+33]
   elif mode=='repeat232_boundary':ff=np.repeat(np.asarray(target[0]['features'][tt])[None],32,axis=0);ss=np.repeat(target[0]['states'][tt:tt+1],32,axis=0)
   else:ff=np.repeat(np.asarray(donor[0]['features'][td])[None],32,axis=0);ss=np.repeat(donor[0]['states'][td:td+1],32,axis=0)
   prob,_=run(model,ff,ss,torch.from_numpy(donor[2][td].copy())[None,None],torch.from_numpy(target[0]['states'][tt].copy())[None])
   graft.append({'injected_count':label,'source_t':td,'target_t':tt,'mode':mode,'injected_readout':donor[1][td].tolist(),**summarize(prob)})
 print('hold_and_graft_complete',flush=True)
 a,b=cache['expert_232'][0],cache['expert_221'][0];f=np.array(a['features']);donorf=np.array(b['features']);spatial=[]
 candidates=[('native232',f),('initial_background_offset',f-f[30:31]+donorf[30:31])]
 for row in range(4):
  v=f.copy();v[:,row*4:(row+1)*4]=donorf[:,row*4:(row+1)*4];candidates.append((f'replace_row{row}',v))
 for name,ff in candidates:
  pp,hh=run(model,ff,a['states']);spatial.append({'mode':name,'histogram':np.bincount(pp.argmax(-1),minlength=3).tolist(),'boundary_predictions':[{'t':t,'p':pp[t].tolist(),'prediction':int(pp[t].argmax())} for t in a['metadata']['boundary_steps']]})
 print('spatial_complete',flush=True)
 # Probe whether the first or second delivery suffix can be read after exchanging only initial prefix state.
 restarts=[]
 for name,t in [('expert_221',155),('expert_232',154),('test_overpick1197',360),('test_overpick1197',410)]:
  ep,p,h=cache[name];n=min(len(ep['states'])-t,64)
  for mode in ['native','reset_hidden']:
   hh=torch.from_numpy(h[t-1].copy())[None,None] if mode=='native' else None
   pp,_=run(model,ep['features'][t:t+n],ep['states'][t:t+n],hh,torch.from_numpy(ep['states'][t-1].copy())[None])
   restarts.append({'name':name,'t':t,'mode':mode,**summarize(pp)})
 assert before==digest(model)
 result={'checkpoint':selected['checkpoint'],'parameter_hash_before_after':before,'optimizer_updates':0,'actor_loaded':False,'device':'cpu','coverage':coverage,'events':event_rows,'native_numerical_checks':model_rows,'hold_interventions':hold,'hidden_grafts':graft,'spatial_interventions':spatial,'hidden_reset_interventions':restarts,
  'limits':'All fixed-weight hidden/feature interventions are off-manifold diagnostics. No shifted or hybrid feature experiment is a real image or deployed-policy success result. No training or test checkpoint selection occurred.'}
 (D/'diagnosis.json').write_text(json.dumps(result,indent=2));print('DONE',before,flush=True)
if __name__=='__main__':main()

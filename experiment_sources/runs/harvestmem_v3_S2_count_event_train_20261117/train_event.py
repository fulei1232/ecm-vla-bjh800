"""Exactly800updates on4A100; the actor is absent from the optimization process."""
import datetime,json,math,os,time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from settings import *
from event_model import *
from event_eval import evaluate_split,selection_score
REST=np.array([-1.7306,-.5484,-.0061,2.0666,-.181,.0534,-1.3933])

def main():
 rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK']);assert world==4
 torch.cuda.set_device(local);device=torch.device('cuda',local);dist.init_process_group('nccl');torch.set_num_threads(2)
 assert json.loads((R/'label_and_writer_audit.json').read_text())['passed'];pre=json.loads((R/'preflight.json').read_text());spec=json.loads((R/'event_protocol.json').read_text());assert spec['optimizer_updates']==800
 tests=self_check(device);torch.manual_seed(42);model=DDP(EventReader().to(device),device_ids=[local]);opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
 episodes=[load_episode(name) for name in pre['splits']['train']]
 for ep in episodes:
  y=ep['counts'];t=np.flatnonzero(np.diff(y))+1;near=np.zeros(len(y),bool)
  for j in t:near[max(0,j-8):min(len(y),j+9)]=True
  raw=np.load(R/'data'/ep['name']/'states.npy');ep['hard_hold']=near|((y==2)&(np.max(abs(raw[:,:7]-REST),axis=1)>.2))
 rng=np.random.default_rng(42+1009*rank);curves=[];validations={};start=time.monotonic();(R/'checkpoints').mkdir(exist_ok=True)
 if rank==0:(R/'training_preflight.json').write_text(json.dumps({**tests,'world_size':world,'original_actor_loaded':False,'original_actor_updates':0,'optimizer_parameters':[n for n,_ in model.module.named_parameters()]},indent=2))
 try:
  for step in range(1,801):
   model.train();batch=[]
   for _ in range(2):
    ep=episodes[int(rng.integers(len(episodes)))];variant=int(rng.integers(1,100000)) if rng.random()<.25 else 0;ids,_=repeat_indices(ep['static'],variant)
    batch.append((np.asarray(ep['features'][ids]),ep['states'][ids],event_targets(ep['counts'][ids]),ep['hard_hold'][ids]))
   length=max(len(b[1]) for b in batch);f=torch.zeros((2,length,16,2048),device=device);q=torch.zeros((2,length,8),device=device);target=torch.full((2,length),-100,dtype=torch.long,device=device);hard=torch.zeros((2,length),dtype=torch.bool,device=device)
   for i,(ff,qq,yy,hh) in enumerate(batch):
    n=len(yy);f[i,:n]=torch.from_numpy(ff).to(device);q[i,:n]=torch.from_numpy(qq).to(device);target[i,:n]=torch.from_numpy(yy).to(device);hard[i,:n]=torch.from_numpy(hh).to(device)
   lr=(1e-4+.5*9e-4*(1+math.cos(math.pi*(step-1)/799)))*min(step/20,1)
   for group in opt.param_groups:group['lr']=lr
   opt.zero_grad(set_to_none=True);logits,*_=model(f,q);ce=torch.nn.functional.cross_entropy(logits.transpose(1,2),target,reduction='none',ignore_index=-100);losses=[]
   for i in range(2):
    masks=[target[i]>0,(target[i]==0)&hard[i],(target[i]==0)&~hard[i]];terms=[(ce[i][m].mean(),w) for m,w in zip(masks,[.4,.3,.3]) if torch.any(m)]
    losses.append(sum(value*w for value,w in terms)/sum(w for _,w in terms))
   loss=torch.stack(losses).mean();loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
   pred=logits.detach().argmax(-1);valid=target!=-100;active=target>0;correct_event=(pred==target)&active
   values=torch.tensor([loss.item(),int(((pred==target)&valid).sum()),int(valid.sum()),int(correct_event.sum()),int(active.sum()),int(((pred>0)&valid).sum()),float(norm)],device=device);dist.all_reduce(values)
   if rank==0 and (step==1 or step%20==0):
    row={'step':step,'loss':float(values[0]/world),'frame_accuracy':float(values[1]/values[2]),'event_pulse_recall':float(values[3]/values[4]) if values[4]>0 else None,'event_pulse_precision':float(values[3]/values[5]) if values[5]>0 else None,'gradient_norm':float(values[6]/world),'lr':lr,'wall_s':round(time.monotonic()-start,2)};curves.append(row);(R/'training_curves.json').write_text(json.dumps(curves,indent=2));print(json.dumps(row),flush=True)
   del f,q,target,hard,logits,ce,losses,loss
   if step in spec['checkpoint_steps']:
    dist.barrier()
    if rank==0:
     model.module.eval();torch.save({'model':{k:v.detach().cpu() for k,v in model.module.state_dict().items()},'step':step,'seed':42,'architecture':'event_visual32_delta_gru128'},R/f'checkpoints/step{step}.pt')
     results=evaluate_split(model.module,pre['splits']['validation'],device,spec['threshold_candidates']);validations[step]=results;(R/'validation.json').write_text(json.dumps(validations,indent=2))
     print('validation',step,{k:{'gate':v['gate'],'score':selection_score(v)} for k,v in results.items()},flush=True)
    dist.barrier()
  if rank==0:(R/'training_complete.json').write_text(json.dumps({'completed':True,'updates':800,'devices':4,'actor_updates':0,'wall_s':time.monotonic()-start,'finished_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()},indent=2))
 finally:dist.destroy_process_group()
if __name__=='__main__':main()

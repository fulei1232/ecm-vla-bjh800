"""Four-GPU DDP trains only the new reader; the original VLA is never loaded here."""
import datetime,json,math,os,random,time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from settings import *
from side_count import SideCount,load_episode,repeat_indices,evaluate_episode,count_gate,self_check

def main():
 rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK']);assert world==4
 torch.cuda.set_device(local);device=torch.device('cuda',local);dist.init_process_group('nccl')
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 pre=json.loads((R/'preflight.json').read_text());assert pre['passed']
 spec=json.loads((R/'count_training_protocol.json').read_text());steps=spec['optimizer_updates']
 check=self_check(device)
 torch.manual_seed(42);model=SideCount().to(device);model=DDP(model,device_ids=[local])
 params=list(model.module.named_parameters());assert all(not any(token in n for token in ['PaliGemma','mem_encoder','actor']) for n,_ in params)
 optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
 episodes=[load_episode(n) for n in pre['splits']['train']]
 validation=[load_episode(n) for n in pre['splits']['validation']] if rank==0 else []
 rng=np.random.default_rng(42+rank*1009);curves=[];validations={};start=time.monotonic()
 out=R/'count_checkpoints';out.mkdir(exist_ok=True)
 if rank==0:(R/'count_training_preflight.json').write_text(json.dumps({**check,'world_size':world,'optimizer_parameter_names':[n for n,_ in params],
      'original_actor_loaded_into_training_process':False,'original_actor_trainable_parameters':0,'global_episode_batch':8},indent=2))
 try:
  for step in range(1,steps+1):
   model.train();batch=[]
   for _ in range(2):
    ep=episodes[int(rng.integers(len(episodes)))];variant=int(rng.integers(1,100000)) if rng.random()<.25 else 0
    ids,_=repeat_indices(ep['static'],variant)
    batch.append((np.asarray(ep['features'][ids]),ep['states'][ids],ep['counts'][ids]))
   length=max(len(x[1]) for x in batch)
   features=torch.zeros((2,length,16,2048),dtype=torch.float32,device=device)
   states=torch.zeros((2,length,8),dtype=torch.float32,device=device)
   targets=torch.full((2,length),-100,dtype=torch.long,device=device)
   for i,(f,s,y) in enumerate(batch):
    n=len(y);features[i,:n]=torch.from_numpy(f).to(device);states[i,:n]=torch.from_numpy(s).to(device);targets[i,:n]=torch.from_numpy(y).to(device)
   fraction=(step-1)/max(steps-1,1);lr=(1e-4+.5*(1e-3-1e-4)*(1+math.cos(math.pi*fraction)))*min(step/20,1)
   for group in optimizer.param_groups:group['lr']=lr
   optimizer.zero_grad(set_to_none=True);logits,_,_=model(features,states)
   ce=torch.nn.functional.cross_entropy(logits.transpose(1,2),targets,reduction='none',ignore_index=-100)
   losses=[]
   for i in range(2):
    losses.append(torch.stack([ce[i][targets[i]==k].mean() for k in range(3) if torch.any(targets[i]==k)]).mean())
   loss=torch.stack(losses).mean();loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
   valid=targets!=-100;prediction=logits.detach().argmax(-1)
   metrics=torch.tensor([loss.item(),int(((prediction==targets)&valid).sum()),int(valid.sum()),float(norm)],device=device)
   dist.all_reduce(metrics)
   if rank==0 and (step==1 or step%20==0):
    row={'step':step,'loss':float(metrics[0]/world),'frame_accuracy':float(metrics[1]/metrics[2]),'grad_norm':float(metrics[3]/world),'lr':lr,'wall_s':round(time.monotonic()-start,1)}
    curves.append(row);print(json.dumps(row),flush=True);(R/'count_training_curves.json').write_text(json.dumps(curves,indent=2))
   del features,states,targets,logits,ce,losses,loss
   if step in spec['checkpoint_steps']:
    dist.barrier()
    if rank==0:
     model.module.eval();torch.save({'model':{k:v.detach().cpu() for k,v in model.module.state_dict().items()},'step':step,'seed':42,'architecture':'independent_spatial32_frame128_gru128'},out/f'step{step}.pt')
     rows=[evaluate_episode(model.module,ep,variant,device) for ep in validation for variant in [0,11,23]]
     validations[step]={'gate':count_gate(rows),'rows':rows};(R/'count_validation.json').write_text(json.dumps(validations,indent=2))
     print('validation',step,json.dumps(validations[step]),flush=True)
    dist.barrier()
  if rank==0:(R/'count_training_complete.json').write_text(json.dumps({'completed':True,'updates':steps,'devices':4,'actor_updates':0,'wall_s':time.monotonic()-start,'finished_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()},indent=2))
 finally:dist.destroy_process_group()
if __name__=='__main__':main()

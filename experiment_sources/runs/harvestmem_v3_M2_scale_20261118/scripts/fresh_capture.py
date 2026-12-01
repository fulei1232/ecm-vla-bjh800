from common import *
from simulation import make_env,facts
from eval_episode import _front_wrist_state
from memory_management.count_decision import ReleaseTrigger
import argparse,numpy as np,pickle
parser=argparse.ArgumentParser();parser.add_argument('index',type=int);args=parser.parse_args()
entry=json.loads((RUN/'fresh/selection.json').read_text())['rows'][args.index];folder=RUN/'fresh'/f"layout_{args.index:02d}"
expert=json.loads((folder/'expert/result.json').read_text());assert expert['r12_layout_seed']==entry['seed'] and expert['N']==entry['N']
gt=[json.loads(l) for l in (folder/'expert/demo_gt.jsonl').read_text().splitlines()]
env,_=make_env('count');u=env.unwrapped
try:
    obs,_=env.reset(seed=entry['seed']);trigger=ReleaseTrigger(u.layout.basket);trigger.observe(0,None,facts(u)['q'][7:9],facts(u)['tcp'])
    geometry=hashlib.sha256(json.dumps(u.original_geometry,sort_keys=True,default=lambda x:np.asarray(x).tolist()).encode()).hexdigest();assert geometry==entry['layout_sha256']
    im,wr,state=_front_wrist_state(u,obs);front=[im];states=[state];commands=[];anchors={};rows=[]
    for i,x in enumerate(gt):
        if x['executed_action'] is None:break  # Terminal observation after an expert failure has no action.
        command=np.asarray(x['executed_action'],np.float32)
        assert command.shape==(8,) and np.isfinite(command).all()
        obs,_,done,trunc,info=env.step(command);f=facts(u);commands.append(command);im,wr,state=_front_wrist_state(u,obs);front.append(im);states.append(state)
        released=trigger.observe(f['timestep'],float(command[7]),f['q'][7:9],f['tcp'])
        if released and f['k'] in (entry['N']-1,entry['N']) and str(f['k']) not in anchors:
            assert f['timestep']==i+1 and not bool(done) and not bool(trunc)
            k=f['k'];rawpath=folder/f'raw_k{k}.pkl';rawpath.write_bytes(pickle.dumps(dict(image=im,wrist_image=wr,state=state,prompt=u.layout.instruction.lower()),protocol=5))
            anchors[str(k)]=f
            rows.append(dict(id=30000+2*args.index+(k-(entry['N']-1)),episode=entry['episode'],t=f['timestep'],k=k,N=entry['N'],label='continue' if k<entry['N'] else 'stop',split='fresh_holdout',seed=entry['seed'],layout_sha256=geometry,fresh=True,fresh_dir=str(folder),raw_path=str(rawpath),feature_root=str(folder/'features')))
        if len(anchors)==2 or bool(done) or bool(trunc):break
    np.savez_compressed(folder/'prefix.npz',commands=np.asarray(commands),front=np.asarray(front),state=np.asarray(states))
    write_json(folder/'capture.json',dict(entry=entry,expert_success=expert['success'],expert_outcome=expert['outcome'],anchors=anchors,rows=rows,complete=len(anchors)==2,prefix_sha256=sha(folder/'prefix.npz')))
    print('FRESH_CAPTURE',args.index,'anchors',list(anchors),'expert_success',expert['success'],flush=True)
finally:env.close()

"""Paired closed-loop subtask; native termination remains authoritative."""
import argparse,pickle,time,traceback
from multiprocessing.connection import Client
from simulation import *
from fresh_simulation import replay
from eval_episode import Episode,_front_wrist_state
import imageio.v2 as imageio
from fruit_picking.solver import PlanningFailure

spec=json.loads((RUN/'protocol.json').read_text())
class Finished(Exception):pass
def rpc(value):
    with Client(str(SOCKET),family='AF_UNIX',authkey=b'n10-frozen-closedloop') as conn:
        conn.send(value);reply=conn.recv()
    if not reply['ok']:raise RuntimeError(reply['error'])
    return reply['result']

class Trial:
    planner_reach_to_target=Episode.planner_reach_to_target
    def __init__(self,env,pair,k,worker):
        self.env=env;self.u=env.unwrapped;self.pair=pair;self.row=pair['row'];self.k=k;self.is_continue=k<pair['row']['N'];self.worker=worker
        self.path=RUN/'cases'/f"pair_{pair['pair_id']:03d}_k{k}"
        self.path.mkdir(exist_ok=False)
        self.trace=(self.path/'steps.jsonl').open('w');self.timeline_file=(self.path/'events.jsonl').open('w')
        self.pending_images=[];self.pending_states=[];self.queries=[];self.signals=[]
        self.planner_calls=0;self.planner_steps=0;self.policy_steps=0;self.new_detached=set();self.delivery_streak={}
        self.off_checks=0;self.off_command=None;self.first_signal=None;self.end=None;self.terminated=False;self.truncated=False;self.last_info={};self.step_count=0
        self.command_clips=0;self.command_projections=0;self.planner_would_clip=0;self.max_finish_streak=0
        self.started=time.monotonic()
    def begin(self):
        anchor,rest_tcp,rest_q,original=replay(self.env,self.row)
        self.u.get_obs=original
        self.anchor=anchor;self.rest_q=rest_q
        assert np.array_equal(np.asarray(spec['rest']),rest_q[:7])
        assert anchor['k']==self.row['k'] and anchor['k'] in (self.row['N']-1,self.row['N']) and int(self.u.layout.n_pick)==self.row['N']
        native=self.u.v2_spec
        assert native.finish_hold_steps==40 and native.rest_joint_tolerance_rad==.05 and native.static_velocity_rad_s==.05
        assert native.open_finger_min_m==.03 and native.receipt_steps==2 and native.budget==2800
        # Exact audited prefix was replayed; start at its known release decision event.
        self.controller=DecisionController(self.u.layout.basket,rest_tcp,rest_q)
        self.controller.phase='decision';self.controller.window_start=self.row['t'];self.controller.window_tcp=np.asarray(anchor['tcp'])
        self.controller.last_t=self.controller.trigger.last_t=self.row['t']
        assert dataclasses.asdict(self.controller.spec)==spec['decision_spec']
        self.base_robot=set(np.flatnonzero(np.asarray(self.u.attached,bool)&~np.asarray(self.u.wind_detached,bool)&self.u.present).tolist())
        self.base_basket=set(np.flatnonzero(self.u.in_basket()&~np.asarray(self.u.wind_detached,bool)).tolist())
        self.front,self.wrist,self.state=_front_wrist_state(self.u,self.u.get_obs())
        raw=pickle.loads((Path(self.row['raw_path']) if 'raw_path' in self.row else DATA/'data'/f"{self.row['sample_index']}.pkl").read_bytes())
        assert abs(self.state-raw['state']).max()<1e-6
        self.initial_image_audit={key:dict(max_abs=int(abs(a.astype(int)-b.astype(int)).max()),different_fraction=float(np.mean(a!=b)))
            for key,a,b in [('front',self.front,raw['image']),('wrist',self.wrist,raw['wrist_image'])]}
        # The first query deliberately matches the previous exact cached anchor observation.
        self.front,self.wrist,self.state=raw['image'].copy(),raw['wrist_image'].copy(),raw['state'].copy()
        self.prompt=raw['prompt'];assert self.prompt==self.u.layout.instruction.lower()
        imageio.imwrite(self.path/'anchor.png',np.concatenate([self.front,self.wrist],axis=1))
        self.reset_audit=rpc(dict(op='reset',worker=self.worker,pair_id=self.pair['pair_id'],k=self.k))
    def candidates(self):
        hanging=self.u.hanging();positions=self.u.fruit_positions()
        return [(slot,positions[a]) for slot,a in enumerate(self.u.hanging_slot) if a is not None and bool(hanging[a])]
    def emit(self,command,source,labels=None):
        u=self.u;q=u.agent.robot.get_qpos()[0].cpu().numpy()
        guarded,guard=guard_v2(np.asarray(command,np.float64),q,GUARD)
        actual=np.asarray(guarded if source=='policy' else command,np.float32)
        if source=='policy':
            if self.off_command is not None:
                expected=guard_v2(np.asarray(self.off_command,np.float64),q,GUARD)[0]
                assert np.array_equal(actual,np.asarray(expected,np.float32));self.off_checks+=1
            self.policy_steps+=1;self.command_clips+=bool(guard['guard_clipped']);self.command_projections+=bool(guard['guard_projection'])
        else:self.planner_steps+=1;self.planner_would_clip+=bool(guard['guard_clipped'])
        obs,_,term,trunc,info=self.env.step(actual)
        self.step_count+=1;self.terminated=bool(term);self.truncated=bool(trunc)
        self.last_info={k:(v.item() if hasattr(v,'numel') and v.numel()==1 else v) for k,v in info.items() if k in ('success','fail','v2_reason','n_in_basket','v2_robot_picked','v2_finish_streak')}
        self.front,self.wrist,self.state=_front_wrist_state(u,obs)
        self.pending_images.append(self.front.copy());self.pending_states.append(self.state.copy())
        now=facts(u)
        event=self.controller.observe(now['timestep'],float(actual[7]),now['q'][7:9],now['tcp'],now['q'][:7],self.candidates())
        if event['signal'] is not None:
            record=dict(t=now['timestep'],relative_t=self.step_count,**event)
            self.signals.append(record);self.timeline_file.write(json.dumps(record)+'\n');self.timeline_file.flush()
            if self.first_signal is None:self.first_signal=event['signal']
        robot=set(np.flatnonzero(np.asarray(u.attached,bool)&~np.asarray(u.wind_detached,bool)&u.present).tolist())
        self.new_detached|=robot-self.base_robot
        basket=set(np.flatnonzero(u.in_basket()&~np.asarray(u.wind_detached,bool)).tolist())
        for a in self.new_detached:self.delivery_streak[a]=self.delivery_streak.get(a,0)+1 if a in basket else 0
        delivered=[a for a,n in self.delivery_streak.items() if n>=spec['receipt_steps']]
        self.max_finish_streak=max(self.max_finish_streak,int(u.finish_streak))
        self.trace.write(json.dumps(dict(t=now['timestep'],relative_t=self.step_count,source=source,
            query=len(self.queries)-1,command=np.asarray(command).tolist(),executed=actual.tolist(),guard=guard,
            q=now['q'],qvel=now['qvel'],tcp=now['tcp'],k=now['k'],finish_streak=int(u.finish_streak),
            new_detached=sorted(self.new_detached),new_delivered=delivered,event=event,info=self.last_info,
            terminated=bool(term),truncated=bool(trunc)),default=lambda v:v.item() if isinstance(v,np.generic) else str(v))+'\n')
        self.trace.flush()
        # These are absorbing subtask endpoints, never substituted model actions.
        if not self.is_continue and (event['signal']=='continue' or self.new_detached or (basket-self.base_basket)):
            self.end='stop_unstable_continue' if event['signal']=='continue' else 'stop_extra_pick'
        elif self.is_continue and len(delivered)==1 and now['k']==self.row['k']+1 and len(self.new_detached)==1 and not bool(info['fail'][0]):
            self.end='next_pick_delivered'
        elif bool(term) or bool(trunc):self.end='native_'+str(info.get('v2_reason'))
        elif self.is_continue and self.row['k']==self.row['N'] and self.step_count==16:self.end='semantic_window'
        if spec.get('collection_only') and self.step_count>=32 and not self.end:self.end='collection_window'
        if self.end:raise Finished()
        return event
    def planner_step(self,command,labels):return self.emit(command,'planner',labels)
    def run(self):
        error=None
        try:
            self.begin()
            while not self.end:
                obs={'observation/image':self.front,'observation/wrist_image':self.wrist,'observation/state':self.state,
                     'prompt':self.prompt,'count_k':np.int32(self.k),'decision_active':np.bool_(self.controller.decision_active)}
                result=rpc(dict(op='infer',worker=self.worker,obs=obs,t=int(self.u.control_steps),images=self.pending_images,states=self.pending_states))
                self.pending_images=[];self.pending_states=[]
                self.queries.append(dict(query=result['query'],t=int(self.u.control_steps),decision_active=bool(obs['decision_active']),infer_ms=result['infer_ms'],history_last_t=result['history_last_t']))
                for i,command in enumerate(result['actions'][:16]):
                    self.off_command=None if result['off_reference'] is None else result['off_reference'][i]
                    event=self.emit(command,'policy')
                    if event['interrupt_chunk']:break
                if self.controller.phase=='planner':
                    self.planner_calls+=1
                    self.planner_reach_to_target(self.controller.pending_target)
                    self.controller.planner_handoff()
        except Finished:pass
        except PlanningFailure as exc:self.end='planner_failure';self.failure_detail=repr(exc)
        except BaseException:error=traceback.format_exc();self.end='infrastructure_error'
        finally:
            self.trace.close();self.timeline_file.close()
        result=dict(pair_id=self.pair['pair_id'],event_id=self.row['id'],split=self.row['branch_split'],N=self.row['N'],noise_seed=self.pair['noise_seed'],input_k=self.k,
            anchor=getattr(self,'anchor',None),first_signal=self.first_signal,end=self.end,error=error,steps=self.step_count,
            policy_steps=self.policy_steps,planner_steps=self.planner_steps,planner_calls=self.planner_calls,
            queries=self.queries,signals=self.signals,native_info=self.last_info,native_terminated=self.terminated,native_truncated=self.truncated,
            max_finish_streak=self.max_finish_streak,new_detached=sorted(self.new_detached),delivery_streak=self.delivery_streak,
            guard_clips=self.command_clips,guard_projections=self.command_projections,planner_would_clip=self.planner_would_clip,
            initial_image_audit=getattr(self,'initial_image_audit',None),input_contract=getattr(self,'reset_audit',None),wall_s=time.monotonic()-self.started)
        result['failure_detail']=getattr(self,'failure_detail',None)
        result['off_policy_steps_checked']=self.off_checks
        result['physical_k']=self.row['k']
        result['behavior_success']=((self.end=='semantic_window' and self.first_signal=='continue' if self.row['k']==self.row['N'] else self.end=='next_pick_delivered') if self.is_continue else
            self.end=='native_finish_signal' and self.max_finish_streak>=40 and not self.new_detached and self.planner_calls==0 and self.last_info.get('n_in_basket')==self.row['k'])
        result['strict_success']=result['behavior_success'] and self.first_signal==('continue' if self.is_continue else 'stop')
        write_json(self.path/'result.json',result)
        if hasattr(self,'front'):imageio.imwrite(self.path/'final.png',np.concatenate([self.front,self.wrist],axis=1))
        print('RESULT',self.pair['pair_id'],self.k,result['first_signal'],self.end,result['strict_success'],self.step_count,flush=True)
        if error:raise RuntimeError(error)
        return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int,required=True);args=p.parse_args()
    env,_=make_env('count')
    try:
        for pair in spec['pairs'][args.worker::spec['workers']]:
            final=RUN/'results'/f"pair_{pair['pair_id']:03d}.json"
            if final.exists():continue
            n=pair['row']['N'];ks=[n] if spec.get('collection_only') else [n-1,n]
            existing=[RUN/'cases'/f"pair_{pair['pair_id']:03d}_k{k}"/'result.json' for k in ks]
            assert not any(p.exists() for p in existing),'partial pair requires explicit infrastructure recovery'
            values=[Trial(env,pair,k,args.worker).run() for k in ks]
            if len(values)==2:
                a,b=values;assert a['anchor']==b['anchor']
                result=dict(pair_id=pair['pair_id'],exact_anchor=True,initial_inputs_except_k_exact=True,strict_success=a['strict_success'] and b['strict_success'],continue_result=a,stop_result=b)
            else:result=dict(pair_id=pair['pair_id'],exact_anchor=True,stop_result=values[0],collection_only=True)
            write_json(final,result)
    finally:env.close()

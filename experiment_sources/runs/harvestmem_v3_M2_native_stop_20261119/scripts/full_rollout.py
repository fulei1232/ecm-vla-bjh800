"""Native full episodes with matched oracle or autonomous count inputs."""
from rollout import *
from eval_episode import _front_wrist_state
from receipt_memory import ReceiptMemory

class FullTrial(Trial):
    def begin(self):
        obs,_=self.env.reset(seed=self.row['seed']);self.u=self.env.unwrapped;u=self.u
        assert int(u.layout.n_pick)==self.row['N'] and u.v2_spec.budget==2800
        assert (u.v2_spec.finish_hold_steps,u.v2_spec.rest_joint_tolerance_rad,u.v2_spec.static_velocity_rad_s,u.v2_spec.open_finger_min_m)==(40,.05,.05,.03)
        self.anchor=facts(u);self.rest_q=np.asarray(u.agent.keyframes['rest'].qpos)
        self.controller=DecisionController(u.layout.basket,np.asarray(self.anchor['tcp']),self.rest_q)
        assert dataclasses.asdict(self.controller.spec)==spec['decision_spec']
        self.controller.observe(0,None,self.anchor['q'][7:9],self.anchor['tcp'],self.anchor['q'][:7],self.candidates())
        calibration=json.loads(Path(spec['memory_calibration']).read_text())
        self.memory=ReceiptMemory(u.layout.basket,calibration['threshold']);self.memory.observe(0,None,self.anchor['q'][7:9],self.anchor['tcp'])
        self.memory_audit=[];self.last_release_truth=0;self.first_decisions=[];self.seen_cycles=set();self.query_k=0
        self.front,self.wrist,self.state=_front_wrist_state(u,obs);self.prompt=u.layout.instruction.lower()
        raw=dict(image=self.front.copy(),wrist_image=self.wrist.copy(),state=self.state.copy(),prompt=self.prompt)
        self.reset_audit=rpc(dict(op='reset',worker=self.worker,pair_id=self.pair['pair_id'],k=0,whole_episode=True,raw=raw))
        imageio.imwrite(self.path/'anchor.png',np.concatenate([self.front,self.wrist],axis=1))
    def model_count(self):
        if self.pair['count_source']=='memory':return self.memory.k
        assert self.pair['count_source']=='oracle'
        return int((self.u.in_basket()&~np.asarray(self.u.wind_detached,bool)).sum())
    def emit(self,command,source,labels=None):
        u=self.u;q=u.agent.robot.get_qpos()[0].cpu().numpy()
        guarded,guard=guard_v2(np.asarray(command,np.float64),q,GUARD)
        actual=np.asarray(guarded if source=='policy' else command,np.float32)
        if source=='policy':
            if self.off_command is not None:
                expected=guard_v2(np.asarray(self.off_command,np.float64),q,GUARD)[0]
                assert np.array_equal(actual,np.asarray(expected,np.float32));self.off_checks+=1
            self.policy_steps+=1;self.command_clips+=bool(guard['guard_clipped']);self.command_projections+=bool(guard['guard_projection'])
        else:self.planner_steps+=1
        obs,_,term,trunc,info=self.env.step(actual);self.step_count+=1;self.terminated=bool(term);self.truncated=bool(trunc)
        self.last_info={k:(v.item() if hasattr(v,'numel') and v.numel()==1 else v) for k,v in info.items() if k in ('success','fail','v2_reason','n_in_basket','v2_robot_picked','v2_finish_streak')}
        self.front,self.wrist,self.state=_front_wrist_state(u,obs);self.pending_images.append(self.front.copy());self.pending_states.append(self.state.copy())
        now=facts(u)
        event=self.controller.observe(now['timestep'],float(actual[7]),now['q'][7:9],now['tcp'],now['q'][:7],self.candidates())
        written=self.memory.observe(now['timestep'],float(actual[7]),now['q'][7:9],now['tcp'])
        if written:
            # Ground truth is recorded only after the autonomous write; never fed back.
            self.memory_audit.append(dict(**written,true_count=now['k'],true_increment=now['k']-self.last_release_truth,count_error=self.memory.k-now['k']))
            self.last_release_truth=now['k']
        if event['signal'] is not None:
            record=dict(t=now['timestep'],relative_t=self.step_count,model_count=self.query_k,true_count=now['k'],N=self.row['N'],cycle=self.controller.trigger.cycle,**event)
            self.signals.append(record);self.timeline_file.write(json.dumps(record)+'\n');self.timeline_file.flush()
            if event['signal'] in ('continue','stop','uncertain','no_candidate') and self.controller.trigger.cycle not in self.seen_cycles and self.controller.trigger.cycle>0:
                self.seen_cycles.add(self.controller.trigger.cycle);self.first_decisions.append(record)
        self.max_finish_streak=max(self.max_finish_streak,int(u.finish_streak))
        self.trace.write(json.dumps(dict(t=now['timestep'],source=source,command=np.asarray(command).tolist(),executed=actual.tolist(),q=now['q'],qvel=now['qvel'],tcp=now['tcp'],
            true_count=now['k'],model_count=self.query_k,memory_count=self.memory.k,finish_streak=int(u.finish_streak),event=event,memory_event=written,info=self.last_info,terminated=bool(term),truncated=bool(trunc)))+'\n');self.trace.flush()
        if bool(term) or bool(trunc):self.end='native_'+str(info.get('v2_reason'));raise Finished()
        return event
    def run(self):
        error=None
        try:
            self.begin();fixed=np.r_[self.state[:7],1.].astype(np.float32)
            for _ in range(30):self.emit(fixed,'startup')
            while not self.end:
                if self.controller.phase=='planner':
                    self.planner_calls+=1;self.planner_reach_to_target(self.controller.pending_target);self.controller.planner_handoff()
                self.query_k=self.model_count()
                if not 0<=self.query_k<=10:self.end='count_input_out_of_range';break
                obs={'observation/image':self.front,'observation/wrist_image':self.wrist,'observation/state':self.state,'prompt':self.prompt,
                    'count_k':np.int32(self.query_k),'decision_active':np.bool_(self.controller.decision_active)}
                result=rpc(dict(op='infer',worker=self.worker,obs=obs,t=int(self.u.control_steps),images=self.pending_images,states=self.pending_states))
                self.pending_images=[];self.pending_states=[]
                self.queries.append(dict(query=result['query'],t=int(self.u.control_steps),decision_active=bool(obs['decision_active']),count_k=self.query_k,true_count=facts(self.u)['k'],infer_ms=result['infer_ms']))
                for i,command in enumerate(result['actions'][:16]):
                    self.off_command=None if result['off_reference'] is None else result['off_reference'][i]
                    event=self.emit(command,'policy')
                    if event['interrupt_chunk']:break
        except Finished:pass
        except PlanningFailure as exc:self.end='planner_failure';self.failure_detail=repr(exc)
        except BaseException:error=traceback.format_exc();self.end='infrastructure_error'
        finally:self.trace.close();self.timeline_file.close()
        result=dict(pair_id=self.pair['pair_id'],layout_seed=self.row['seed'],N=self.row['N'],noise_seed=self.pair['noise_seed'],count_source=self.pair['count_source'],
            success=bool(self.last_info.get('success',False)),end=self.end,error=error,failure_detail=getattr(self,'failure_detail',None),steps=self.step_count,native_info=self.last_info,max_finish_streak=self.max_finish_streak,
            final_memory_count=getattr(self,'memory',None).k if hasattr(self,'memory') else None,queries=self.queries,first_decisions=getattr(self,'first_decisions',[]),
            memory_audit=getattr(self,'memory_audit',[]),planner_calls=self.planner_calls,policy_steps=self.policy_steps,planner_steps=self.planner_steps,
            off_policy_steps_checked=self.off_checks,wall_s=time.monotonic()-self.started)
        write_json(self.path/'result.json',result)
        if hasattr(self,'front'):imageio.imwrite(self.path/'final.png',np.concatenate([self.front,self.wrist],axis=1))
        print('FULL_RESULT',self.pair['pair_id'],self.pair['count_source'],self.row['N'],self.pair['noise_seed'],result['success'],self.end,flush=True)
        if error:raise RuntimeError(error)
        return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int,required=True);args=p.parse_args();env,_=make_env('count')
    try:
        for pair in spec['pairs'][args.worker::spec['workers']]:
            path=RUN/'results'/f"pair_{pair['pair_id']:03d}.json"
            if path.exists():continue
            write_json(path,FullTrial(env,pair,0,args.worker).run())
    finally:env.close()

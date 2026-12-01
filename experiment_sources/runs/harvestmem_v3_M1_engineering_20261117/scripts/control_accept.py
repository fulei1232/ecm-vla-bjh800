import sys,json,io,importlib.util,types,copy
from pathlib import Path
import numpy as np
ROOT=Path('/media/fulei/fuleivla/ecm_vla');OUT=ROOT/'runs/harvestmem_v3_M1_engineering_20261117';sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/harvestmem_v3')]
from memory_management.count_decision import DecisionController

def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
old=load('m1_old_eval',OUT/'source_before/eval_episode.py');new=load('m1_new_eval',ROOT/'scripts/harvestmem_v3/eval_episode.py')
class Array:
 def __init__(self,x):self.x=np.asarray(x)
 def __getitem__(self,key):return Array(self.x[key])
 def cpu(self):return self
 def numpy(self):return self.x

def run(mod,active=False,audit_variant=0,enforce=False):
 log=[];inputlog=[]
 class E(mod.Episode):
  def reset(self):
   self.out.mkdir(parents=True,exist_ok=True);self.instruction='put exactly 2 fruits into the basket.'
   self.front=np.zeros((2,2,3),np.uint8);self.wrist=self.front.copy();self.state=np.r_[np.zeros(7),.04];self.q=np.r_[np.zeros(7),.04,.04];self.tcp=np.array([0,0,.5]);self.self_checks={'slot_xy':{}};self.slot_xy={}
   self.oracle=types.SimpleNamespace(n_pick=2);self.latest_oracle=types.SimpleNamespace(phase='pick',subgoal='x',target_slot=3,events=[])
   self.u=types.SimpleNamespace(control_steps=0,layout=types.SimpleNamespace(n_pick=2),in_basket=lambda:np.array([True,True]),wind_detached=np.array([False,False]),original_geometry=[],agent=types.SimpleNamespace(robot=types.SimpleNamespace(get_qpos=lambda:Array(self.q[None]))))
   self.trace_file=io.StringIO();self.actions_file=io.StringIO();self.timeline_file=io.StringIO()
   if active:
    self.count_controller=DecisionController({'center':[0,0,0],'height':.1,'inner_half':.1},self.tcp,np.zeros(7));self.count_controller.observe(0,None,self.q[7:9],self.tcp,self.q[:7],[(3,[.5,.4,.5])])
   return self.front,self.wrist,self.state
  def step(self,action,guard=True):
   t=self.u.control_steps;log.append(('step',t,np.asarray(action).tolist(),guard));self.u.control_steps+=1;t+=1
   self.last_executed_action=np.asarray(action,np.float32);self.q[7:9]=.035 if action[7]<0 else .04
   if 35<=t<=50:self.tcp=np.array([.006*(t-34),.006*(t-34),.5]);self.q[:7]=.1
   self.state=np.r_[self.q[:7],self.q[7]]
   self.latest_oracle=types.SimpleNamespace(phase=('return' if audit_variant else 'pick'),subgoal='fake',target_slot=(None if audit_variant else 3),events=['basket_confirmed','target_selected'])
   if active:
    self.control_event=self.count_controller.observe(t,float(action[7]),self.q[7:9],self.tcp,self.q[:7],[(3,[.5,.4,.5])]);self.planner_pending=self.count_controller.pending_target is not None
   self.last_outcome='timeout' if t>=56 else 'ongoing';self.last_info={'n_in_basket':[2]}
   return self.front,self.wrist,self.state,t>=56,self.last_outcome,{'guard_clipped':False,'guard_projection':False}
  def planner_reach_to_target(self,target):log.append(('planner',self.u.control_steps,target));return True
  def _current_tcp(self):return self.tcp.tolist()
  def close(self):pass
  def run_stop_primitive(self):
   if active:raise AssertionError('GT stop bypass')
   log.append(('stop_primitive',self.u.control_steps));self.stop_trigger_step=self.u.control_steps;self.last_outcome='success'
 class Client:
  def __init__(self,*a):pass
  def reset(self):return {'reset_finished':True}
  def add_buffer(self,x):log.append(('buffer',len(x[0]),x[2]))
  def infer(self,x):
   record={k:(np.asarray(v).tolist() if k!='prompt' else v) for k,v in x.items()};inputlog.append(record)
   # Close then open: release at observation t=34, only four commands consumed from first chunk.
   a=np.tile(np.r_[np.zeros(7),1.],(20,1));a[0,7]=-1. if len(inputlog)==1 else 1.;return {'actions':a}
 mod.make_env=lambda task:(types.SimpleNamespace(close=lambda:None),2800);mod.Episode=E;mod._instruction_selfcheck=lambda:{}
 import openpi_client.websocket_client_policy as wcp;wcp.MMEVLAWebsocketClientPolicy=Client
 import utils;utils.pack_buffer=lambda i,s,start:(i,s,start)
 out=OUT/'control_fixtures'/f'{mod.__name__}_{active}_{audit_variant}_{enforce}'
 args=types.SimpleNamespace(task='count',episode=0,arm='k0',out=out,split='train',seed=4100000,enforce_stop=enforce,planner_reach='all',capture_handoff_frames=False,checkpoint='harvestmem_v3_S2/k0',port=0,context=None,memory='uniform',max_steps=56,debug_stop_at_step=None,count_decision=active,count_input='oracle' if active else 'none')
 result=mod.run_episode(args);assert not result['error'],result['error'];return log,inputlog,result
# Keep original class references across repeated runs.
oldclass=old.Episode;newclass=new.Episode
checks={}
for en in [False,True]:
 old.Episode=oldclass;new.Episode=newclass;a=run(old,enforce=en,audit_variant=1);b=run(new,enforce=en,audit_variant=1);assert a[:2]==b[:2];checks['default_off_'+str(en)]=True
new.Episode=newclass;a=run(new,True,0);new.Episode=newclass;b=run(new,True,1);assert a[:2]==b[:2];checks['audit_gt_phase_events_do_not_control']=True
steps=[x for x in a[0] if x[0]=='buffer'];assert steps[1][1]==4,steps;checks['release_discards_old_chunk_after_4']=True
assert any(x[0]=='planner' and x[1]==50 and x[2]==3 for x in a[0]);checks['continue_gets_target_even_when_count_equals_N']=True
assert a[1][1]['decision_active'] is True and a[1][1]['count_k']==2;checks['fresh_query_has_same_explicit_k_and_causal_gate']=True
# Real production safety methods reject forced stop in new protocol.
x=object.__new__(newclass);x.count_controller=object();x.task='count'
for method,args in [(newclass.run_stop_primitive,()),(newclass.should_stop,(None,True))]:
 try:method(x,*args)
 except (RuntimeError,ValueError):pass
 else:raise AssertionError('stop primitive should be blocked')
checks['forced_stop_rejected']=True
(OUT/'control_accept.json').write_text(json.dumps({'checks':checks,'new_protocol_log':a[0],'model_input_queries':[{k:v for k,v in q.items() if k not in ['observation/image','observation/wrist_image']} for q in a[1]],'scope':'actual run_episode scheduling with deterministic mocked env and policy, not closed-loop capability'},indent=2));print('CONTROL_ACCEPT_COMPLETE',checks,flush=True)

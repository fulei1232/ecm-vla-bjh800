"""Score tabletop RM75 poses with official joint bounds and hard-contact geometric IK."""
import argparse
from itertools import product
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from build_scene import ROOT, scene

FRUITS=json.loads((ROOT/'tree_manifest.json').read_text())['apples']
# Include visible side fruit. Back and interior fruit are also scored in the detailed pass.
CANDIDATES=sorted(FRUITS,key=lambda a:(a['position_m'][1],a['id']))
OPEN=.060
MAX_APPROACH=.105


def tool_rotation(yaw,pitch=0,roll=0):
    y=np.array([-math.sin(yaw)*math.cos(pitch),math.cos(yaw)*math.cos(pitch),math.sin(pitch)])
    x=np.cross(y,(0,0,1));x/=np.linalg.norm(x)
    z=np.cross(x,y)
    return np.column_stack((x*math.cos(roll)+z*math.sin(roll),y,z*math.cos(roll)-x*math.sin(roll)))


class Search:
    def __init__(self, model):
        self.m=model
        self.d=mj.MjData(model)
        self.tcp=model.site('TCP').id
        self.arm=np.array([model.joint(f'joint_{n}').id for n in range(1,8)])
        self.qidx=model.jnt_qposadr[self.arm]
        self.vidx=model.jnt_dofadr[self.arm]
        self.jaws=[model.joint('jaw_'+s).qposadr.item() for s in ('left','right')]
        self.limits=model.jnt_range[self.arm].T.copy()
        self.jacp=np.zeros((3,model.nv))
        self.jacr=self.jacp.copy()
        self.qcur=np.zeros(4)
        self.qtar=np.zeros(4)
        self.ori=np.zeros(3)
        self.arm_geom={g for g in range(model.ngeom) if model.geom_contype[g]==1}
        self.pads={model.geom('pad_left').id,model.geom('pad_right').id}

    def set_pose(self,q,opening=OPEN):
        self.d.qpos[self.qidx]=q
        self.d.qpos[self.jaws]=opening
        mj.mj_kinematics(self.m,self.d)
        mj.mj_comPos(self.m,self.d)

    def collision(self,q,target=None,opening=OPEN):
        self.set_pose(q,opening)
        mj.mj_collision(self.m,self.d)
        for c in self.d.contact[:self.d.ncon]:
            a,b=map(int,c.geom)
            if c.dist>-.00015 or not (a in self.arm_geom or b in self.arm_geom):continue
            if target is not None and target in (a,b) and (a in self.pads or b in self.pads):continue
            return self.m.geom(a).name,self.m.geom(b).name
        return None

    def ik(self,position,rotation,seed,maxiter=70):
        q=np.clip(seed,self.limits[0]+.003,self.limits[1]-.003)
        mj.mju_mat2Quat(self.qtar,np.ascontiguousarray(rotation).ravel())
        for step in range(maxiter):
            self.set_pose(q)
            poserr=position-self.d.site_xpos[self.tcp]
            now=self.d.site_xmat[self.tcp].reshape(3,3)
            mj.mju_mat2Quat(self.qcur, now.ravel())
            mj.mju_subQuat(self.ori,self.qtar,self.qcur)
            worlderr=now@self.ori
            if np.linalg.norm(poserr)<.00048 and np.linalg.norm(worlderr)<.005:
                return q
            mj.mj_jacSite(self.m,self.d,self.jacp,self.jacr,self.tcp)
            J=np.vstack((self.jacp[:,self.vidx],.19*self.jacr[:,self.vidx]))
            error=np.r_[poserr,.19*worlderr]
            delta=J.T@np.linalg.solve(J@J.T+np.eye(6)*(.0014 if step<35 else .0025),error)
            if np.max(np.abs(delta))<.0002:break
            q=np.clip(q+delta*min(1,.29/max(np.abs(delta))),self.limits[0]+.003,self.limits[1]-.003)
        return None

    def path_clear(self,path,target,opening=OPEN):
        for a,b in zip(path,path[1:]):
            for fraction in np.linspace(0,1,max(3,math.ceil(np.max(np.abs(a-b))/.07)+1)):
                if self.collision(a+(b-a)*fraction,target,opening):return False
        return True

    def target_paths(self, item, base, tries=18, preferred=None):
        p=np.array(item['position_m'],dtype=float)
        # Base may sit slightly to one side. Also try diagonal access aligned to the local canopy.
        radial=float(np.clip(math.atan2(p[0],-p[1]),-.52,.52))
        yawlim=.50
        dirs=[(0,0,0),(radial,0,0),(-yawlim,0,0),(yawlim,0,0),
              (radial,-.18,0),(radial,.20,0),(0,-.28,0),(0,.26,0),
              (-.63,-.14,-.20),(.63,-.14,.20),(-.37,.18,.25),(.37,.18,-.25),
              (radial,0,.30),(radial,0,-.30)]
        az=math.atan2(p[1]-base[1],p[0]-base[0])
        seeds=[]
        if preferred is not None:seeds.append(preferred)
        for sign in (1,-1):
            seeds.append([az,sign*.80,0,sign*1.69,0,-sign*1.0,0])
            seeds.append([az-np.pi, -sign*.95,0,-sign*1.50,0,sign*1.0,0])
            seeds.append([az,sign*1.20,sign*1.30,sign*1.7,0,-sign*.72,0])
            seeds.append([az,sign*.50,-sign*1.60,sign*1.7,-.2,sign*.81,0])
        # Deterministic diversity from alternate elbow and wrist branches.
        rng=np.random.default_rng(710+int(item['id'].split('_')[-1]))
        seeds.extend(rng.uniform(self.limits[0]*.78,self.limits[1]*.78,(7,7)))
        targets=self.m.geom(item['id']+'_contact').id
        issued=0
        seen=set()
        for seed_index in range(len(seeds)):
            for direction_index in range(len(dirs)):
                if seed_index+direction_index >= tries:continue
                yaw,pitch,roll=dirs[direction_index]
                key=(round(yaw,3),pitch,roll,seed_index)
                if key in seen:continue
                seen.add(key)
                rot=tool_rotation(yaw,pitch,roll)
                # The wrist must be reachable, not just the TCP.
                forward=rot[:,1]
                wrist=p-forward*.132
                if np.linalg.norm(wrist-np.array(base)-np.array([0,0,.2405]))>.616:continue
                issued+=1
                if issued>tries:return
                q=self.ik(p,rot,seeds[seed_index],maxiter=64)
                if q is None or self.collision(q,targets):continue
                path=[q]
                for d in (.020,.045,.075,MAX_APPROACH):
                    guess=self.ik(p-d*forward,rot,path[-1],maxiter=42)
                    if guess is None or self.collision(guess,targets):break
                    path.append(guess)
                if len(path)!=5 or not self.path_clear(path,targets):continue
                yield dict(target=item['id'],position_m=p.tolist(),forward=forward.tolist(),
                           rotation=rot.tolist(),q_approach_rad=np.array(path[::-1]).tolist())


def planning_model(base):
    assets={f'assets/robot/{p.name}':p.read_bytes() for p in (ROOT/'assets/robot').glob('*.STL')}
    return mj.MjModel.from_xml_string(scene(base,planning=True),assets)


def evaluate(base, items, tries=17):
    k=Search(planning_model(base))
    paths={}
    for item in items:
        plan=next(k.target_paths(item,base,tries=tries),None)
        if plan:paths[item['id']]=plan
    return paths


def rank(base):
    return (len(base['targets']), -abs(base['base'][0]), -.1*abs(base['base'][2]-.41))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',nargs=3,type=float)
    parser.add_argument('--out',type=Path,default=ROOT/'placement.json')
    args=parser.parse_args()
    if args.base:
        paths=evaluate(args.base,CANDIDATES,37)
        print(args.base,list(paths),flush=True)
        result=dict(base=args.base,paths=paths)
    else:
        # 27 workable table locations in front of the tree; compare the same fruit set.
        table_positions=list(product((-.15,0,.15),(-.51,-.60,-.69),(.34,.46,.56)))
        trials=[]
        for base in table_positions:
            paths=evaluate(base,CANDIDATES,14)
            trials.append(dict(base=base,targets=sorted(paths)))
            print(base,len(paths),list(paths),flush=True)
        finalists=sorted(trials,key=rank,reverse=True)[:4]
        scored=[]
        for trial in finalists:
            base=trial['base']
            paths=evaluate(base,CANDIDATES,48)
            scored.append(dict(base=base,targets=sorted(paths),paths=paths))
            print('refined',base,len(paths),list(paths),flush=True)
        best=max(scored,key=rank)
        result=dict(base=best['base'],paths=best['paths'],coarse_trials=trials,
                    finalists=[{k:v for k,v in b.items() if k!='paths'} for b in scored])
    args.out.write_text(json.dumps(result,indent=2))

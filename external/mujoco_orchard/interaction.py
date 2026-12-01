"""Break stem welds using sustained MuJoCo force with bilateral jaw contact."""
from pathlib import Path
import json
import mujoco as mj
import numpy as np

ROOT=Path(__file__).resolve().parent
MANIFEST=json.loads((ROOT/'tree_manifest.json').read_text())
EQUALITY=int(mj.mjtConstraint.mjCNSTR_EQUALITY)


class OrchardInteraction:
    def __init__(self,model,data):
        self.model,self.data=model,data
        self.targets=[item['id'] for item in MANIFEST['apples']]
        self.apple_geom={model.geom(f'{name}_contact').id:i for i,name in enumerate(self.targets)}
        self.pads={model.geom(f'pad_{side}').id:i for i,side in enumerate(('left','right'))}
        self.welds=np.array([model.equality('stem_'+name).id for name in self.targets])
        self.thresholds=np.array([model.numeric_data[model.numeric('pull_N_'+n).adr.item()] for n in self.targets])
        self.tcp=model.site('TCP').id
        self.force_buffer=np.zeros(6)
        self.leaf_geom={model.geom(f'{n}_contact').id:i for i,n in enumerate(MANIFEST['interactive_leaves'])}
        self.robot_geom={g for g in range(model.ngeom) if model.geom_contype[g]==1}
        self.tool_geom={g for g in self.robot_geom if model.geom(g).name.startswith(('gripper_','finger_','pad_'))}
        self.rest=np.zeros((len(self.targets),3))
        self.clear()
        mj.mj_forward(model,data)
        self.calibrate()

    def clear(self):
        self.over_time=np.zeros(len(self.targets))
        self.bilateral_time=np.zeros(len(self.targets))
        self.events=[]
        self.normals=np.zeros((len(self.targets),2))
        self.load=np.zeros(len(self.targets))
        self.contacts=set()
        self.pushed_leaves=set()
        self.tool_touched_leaves=set()

    def reactions(self):
        d=self.data
        forces=np.zeros_like(self.rest)
        first=np.full(self.model.neq,d.nefc)

        # MuJoCo lists six consecutive rows for each soft weld: three XYZ, three angular.
        rows=np.flatnonzero(d.efc_type[:d.nefc]==EQUALITY)
        if len(rows):
            ids=d.efc_id[rows]
            np.minimum.at(first,ids,rows)
        for i,e in enumerate(self.welds):
            if first[e]<d.nefc:
                forces[i]=d.efc_force[first[e]:first[e]+3]
        return forces

    def calibrate(self):
        """Call with the apples attached and no gripper contact, after settling."""
        self.rest[:]=self.reactions()

    def update(self):
        """Evaluate solved forces after mj_step. Opening/drop stays in native dynamics."""
        m,d=self.model,self.data
        normals=self.normals
        normals.fill(0)
        self.contacts.clear()
        self.pushed_leaves.clear()
        self.tool_touched_leaves.clear()
        for k,c in enumerate(d.contact[:d.ncon]):
            a,b=map(int,c.geom)
            if a in self.pads and b in self.apple_geom:
                i,j=self.apple_geom[b],self.pads[a]
            elif b in self.pads and a in self.apple_geom:
                i,j=self.apple_geom[a],self.pads[b]
            else:
                i=j=-1
            if i>=0 and c.efc_address>=0:
                mj.mj_contactForce(m,d,k,self.force_buffer)
                normals[i,j]+=max(0,self.force_buffer[0])
            if b in self.leaf_geom and a in self.robot_geom:
                a,b=b,a
            if a in self.leaf_geom and b in self.robot_geom and c.efc_address>=0:
                leaf=self.leaf_geom[a]
                self.pushed_leaves.add(leaf)
                if b in self.tool_geom:self.tool_touched_leaves.add(leaf)
            if c.dist<-.00050 and (a in self.robot_geom or b in self.robot_geom):
                if a not in self.leaf_geom and b not in self.leaf_geom:
                    self.contacts.add((a,b))
        loads=self.reactions()-self.rest
        opening_axis=d.site_xmat[self.tcp].reshape(3,3)[:,0]
        # Remove the closing-axis component. Uneven jaw squeeze alone cannot detach fruit.
        loading=np.linalg.norm(loads-np.outer(loads@opening_axis,opening_axis),axis=1)
        self.load[:]=loading
        attached=d.eq_active[self.welds]
        pinching=(normals.min(axis=1)>.35)
        self.bilateral_time=np.where(attached & pinching,self.bilateral_time+m.opt.timestep,0)
        above=attached & (self.bilateral_time>=.018) & (loading>=self.thresholds)
        self.over_time=np.where(above,self.over_time+m.opt.timestep,0)
        for i in np.flatnonzero(self.over_time>=.026):
            d.eq_active[self.welds[i]]=False
            self.over_time[i]=0
            self.events.append(dict(apple=self.targets[i],time_s=float(d.time),stem_load_N=float(loading[i]),
                                   threshold_N=float(self.thresholds[i]),pad_normal_N=normals[i].tolist()))
        return self.events

    def step(self):
        mj.mj_step(self.model,self.data)
        return self.update()

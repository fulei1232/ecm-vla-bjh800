"""Replay a physical pick with the official arm, or capture a verified pose/video."""
import argparse
import json
from pathlib import Path
import subprocess
import time

import mujoco as mj
import numpy as np

from interaction import OrchardInteraction, ROOT, MANIFEST
from build_scene import OVERVIEW_AIM

JAW_OPEN=.060


def smooth(x):
    u=np.clip(x,0,1);return u*u*(3-2*u)


class Pick:
    def __init__(self,model,data,plan,interaction=None):
        self.m,self.d=model,data
        self.plan=plan
        self.name=plan['target']
        self.arm=[model.joint(f'joint_{i}').qposadr.item() for i in range(1,8)]
        self.jaw=[model.joint('jaw_'+s).qposadr.item() for s in ('left','right')]
        self.act_arm=[model.actuator(f'servo_joint_{i}').id for i in range(1,8)]
        self.act_jaw=[model.actuator('jaw_'+s+'_motor').id for s in ('left','right')]
        self.site=model.site('TCP').id
        self.apple=model.body(self.name).id
        self.path=np.array(plan['q_approach_rad'])
        self.leaf_sites=[model.site(n+'_tip').id for n in MANIFEST['interactive_leaves']]
        self.leaf_initial=None
        self.leaf_peaks=np.zeros(len(self.leaf_sites))
        self.leaf_touched=set()
        self.leaf_tool_touched=set()
        self.peak_load=0
        self.low_load=0
        self.peak_normals=[0,0]
        self.grasps=0
        self.unexpected={}
        self.samples=[]
        self.fruit_drop_height=None
        self.max_carry_distance=0.
        self.bilateral_carry_steps=0
        self.jaw_release=.0
        self.start=np.array(plan['position_m'],float)
        self.dt=model.opt.timestep
        self.total_steps=int(7.1/self.dt)
        item=next(f for f in MANIFEST['apples'] if f['id']==self.name)
        self.close=np.clip(item['collision_radii_m'][0]-plan.get('squeeze_m',.012),.020,.038)
        if interaction is None:
            self.restart()
        else:
            self.attach_run(interaction)

    def attach_run(self, interaction):
        self.interaction=interaction
        self.index=interaction.targets.index(self.name)
        self.event_offset=len(interaction.events)
        self.started=float(self.d.time)
        self.leaf_initial=self.d.site_xpos[self.leaf_sites].copy()
        self.k=0

    def restart(self):
        mj.mj_resetData(self.m,self.d)
        self.d.qpos[self.arm]=self.path[0]
        self.d.qpos[self.jaw]=JAW_OPEN
        self.d.ctrl[self.act_arm]=self.path[0]
        self.d.ctrl[self.act_jaw]=JAW_OPEN
        mj.mj_forward(self.m,self.d)
        self.attach_run(OrchardInteraction(self.m,self.d))

    def control(self,t):
        path=self.path
        if t<.60:
            return path[0],JAW_OPEN,'settle'
        if t<2.12:
            offset=.105*(1-smooth((t-.60)/1.52))
            q=self.joint_at(offset)
            return q,JAW_OPEN,'approach'
        if t<2.93:
            jaw=JAW_OPEN+(self.close-JAW_OPEN)*smooth((t-2.12)/.58)
            return path[-1],jaw,'close'
        if t<3.42:
            offset=.0012*smooth((t-2.93)/.32)
            return self.joint_at(offset),self.close,'weak pull'
        if t<4.43:
            offset=.0012+.0438*smooth((t-3.42)/1.01)
            return self.joint_at(offset),self.close,'detach'
        if t<5.18:
            offset=.045+.060*smooth((t-4.43)/.75)
            return self.joint_at(offset),self.close,'carry'
        if t<5.91:
            return path[0],self.close+(JAW_OPEN-self.close)*smooth((t-5.43)/.42),'release'
        return path[0],JAW_OPEN,'fall'

    def joint_at(self,offset):
        return np.array([np.interp(offset,[0,.020,.045,.075,.105],x[::-1]) for x in self.path.T])

    def step(self):
        t=self.k*self.dt
        q,jaw,stage=self.control(t)
        self.d.ctrl[self.act_arm]=q
        self.d.ctrl[self.act_jaw]=jaw
        self.interaction.step()
        if self.k==int(.54/self.dt):self.interaction.calibrate()
        it=self.interaction
        normals=it.normals[self.index]
        load=float(it.load[self.index])
        self.peak_normals=np.maximum(self.peak_normals,normals)
        if stage in ('close','weak pull') and normals.min()>.35:self.grasps+=1
        if stage=='weak pull':self.low_load=max(self.low_load,load)
        if self.d.eq_active[it.welds[self.index]]:
            self.peak_load=max(self.peak_load,load)
        else:
            if stage in ('detach','carry') and normals.min()>.15:
                self.bilateral_carry_steps+=1
                self.max_carry_distance=max(self.max_carry_distance,float(np.linalg.norm(self.d.xpos[self.apple]-self.start)))
        if stage=='release' and self.fruit_drop_height is None:
            self.fruit_drop_height=float(self.d.xpos[self.apple,2])
        self.leaf_touched.update(it.pushed_leaves)
        self.leaf_tool_touched.update(it.tool_touched_leaves)
        for a,b in it.contacts:
            names=[self.m.geom(g).name for g in (a,b)]
            if self.name+'_contact' in names and any(n.startswith('pad_') for n in names):continue
            self.unexpected[tuple(names)]=self.unexpected.get(tuple(names),0)+1
        displacement=np.linalg.norm(self.d.site_xpos[self.leaf_sites]-self.leaf_initial,axis=1)
        self.leaf_peaks=np.maximum(self.leaf_peaks,displacement)
        if self.k%10==0:
            self.samples.append(dict(time_s=round(float(self.d.time),3),stage=stage,load_N=round(load,4),
                                normal_N=np.round(normals,4).tolist(),attached=bool(self.d.eq_active[it.welds[self.index]]),
                                fruit_xyz_m=np.round(self.d.xpos[self.apple],6).tolist(),
                                tcp_xyz_m=np.round(self.d.site_xpos[self.site],6).tolist(),
                                joint_angles_rad=np.round(self.d.qpos[self.arm],6).tolist()))
        self.k+=1
        return stage

    def report(self):
        d=self.d;it=self.interaction
        end=np.linalg.norm(d.site_xpos[self.leaf_sites]-self.leaf_initial,axis=1)
        leaves=[dict(name=MANIFEST['interactive_leaves'][i],peak_deflection_mm=round(self.leaf_peaks[i]*1000,3),
                     final_deflection_mm=round(end[i]*1000,4),
                     pushed_by_gripper=i in self.leaf_tool_touched)
                for i in sorted(self.leaf_touched) if self.leaf_peaks[i]>.001 and end[i]<.20*self.leaf_peaks[i]]
        events=it.events[self.event_offset:]
        picked=any(e['apple']==self.name and e['time_s']>=self.started+3.42 for e in events)
        release=float((self.fruit_drop_height if self.fruit_drop_height is not None else self.start[2])-d.xpos[self.apple,2])
        return dict(target=self.name,picked=picked,grasp_detected=self.grasps>10,events=events,peak_pre_break_load_N=round(self.peak_load,4),
                    weak_pull_peak_N=round(self.low_load,4),peak_normal_N=np.round(self.peak_normals,4).tolist(),
                    carry_with_both_pads_s=round(self.bilateral_carry_steps*self.dt,4),carry_displacement_m=round(self.max_carry_distance,5),
                    fall_after_opening_m=round(release,5),fruit_final_xyz_m=d.xpos[self.apple].tolist(),
                    recovered_leaves=leaves,
                    other_hard_contacts=[dict(geoms=pair,steps=n) for pair,n in sorted(self.unexpected.items())],
                    success=bool(picked and self.grasps>10 and self.max_carry_distance>.038 and self.bilateral_carry_steps*self.dt>.25 and release>.12
                                 and len(events)==1 and not self.unexpected))


def run(model,plan,record=None,still=None):
    data=mj.MjData(model)
    trial=Pick(model,data,plan)
    camera='overview'
    enc=None;renderer=None
    if record or still:
        width,height=(960,720)
        renderer=mj.Renderer(model,height=height,width=width)
        if still:
            from PIL import Image
            renderer.update_scene(data,camera=camera)
            Image.fromarray(renderer.render()).save(still)
        if record:
            enc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}',
                '-r','24','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(record)],stdin=subprocess.PIPE)
    for step in range(trial.total_steps):
        trial.step()
        if enc and step%21==0:
            if step*trial.dt>1.9 and step*trial.dt<4.93:camera='closeup'
            else:camera='overview'
            renderer.update_scene(data,camera=camera)
            enc.stdin.write(renderer.render().tobytes())
    if enc:
        enc.stdin.close()
        if enc.wait():raise RuntimeError('ffmpeg failed')
    if renderer:renderer.close()
    return trial.report(),trial.samples


def sequence(model,placement,names):
    """Pick each fruit in one uninterrupted simulation and verify transition contacts."""
    paths=placement['paths']
    data=mj.MjData(model)
    trial=Pick(model,data,paths[names[0]])
    reports=[]
    transitions=[]
    for i,name in enumerate(names):
        if i:
            interaction=trial.interaction
            start,end=names[i-1],name
            key=f'{start}:{end}'
            route=placement.get('transit_waypoints',{})
            waypoints=np.array([trial.path[0],*route.get(key,[]),paths[end]['q_approach_rad'][0]])
            obstructions=set()
            for qa,qb in zip(waypoints,waypoints[1:]):
                steps=int(max(.85,max(abs(qb-qa))/.48)/model.opt.timestep)
                for k in range(1,steps+1):
                    data.ctrl[trial.act_arm]=qa+(qb-qa)*smooth(k/steps)
                    data.ctrl[trial.act_jaw]=JAW_OPEN
                    interaction.step()
                    obstructions.update(tuple(model.geom(g).name for g in pair) for pair in interaction.contacts)
            transitions.append(dict(start=names[i-1],end=name,hard_contacts=sorted(obstructions)))
            trial=Pick(model,data,paths[name],interaction=interaction)
        for _ in range(trial.total_steps):trial.step()
        reports.append(trial.report())
    return dict(picks=reports,transitions=transitions,
                success=all(r['success'] for r in reports) and not any(t['hard_contacts'] for t in transitions),
                fruit_remaining_attached=int(np.sum(data.eq_active[trial.interaction.welds])))


def setup_free_camera(model, data, camera):
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = OVERVIEW_AIM
    direction = camera.lookat - data.cam_xpos[model.camera('overview').id]
    distance = np.linalg.norm(direction)
    camera.distance = distance * 1.12
    camera.azimuth = np.degrees(np.arctan2(direction[1], direction[0]))
    camera.elevation = np.degrees(np.arcsin(direction[2] / distance))


def next_camera(camera, overview, closeup):
    fixed = mj.mjtCamera.mjCAMERA_FIXED
    if camera.type != fixed:
        camera.fixedcamid = overview
        camera.type = fixed
    elif camera.fixedcamid == overview:
        camera.fixedcamid = closeup
    else:
        camera.type = mj.mjtCamera.mjCAMERA_FREE


def viewer(model,paths,targets):
    import mujoco.viewer
    from queue import SimpleQueue
    queue=SimpleQueue()
    data=mj.MjData(model)
    current=0
    trial=Pick(model,data,paths[targets[0]])
    overview,closeup=(model.camera(name).id for name in ('overview','closeup'))
    with mujoco.viewer.launch_passive(model,data,key_callback=queue.put,show_left_ui=False,show_right_ui=False) as display:
        with display.lock():
            setup_free_camera(model, data, display.cam)
        print('Drag to orbit; Esc free camera; C cycle cameras; 1–9 and 0 target; R replay; M manual; SPACE play/pause.',flush=True)
        manual=False
        paused=True
        while display.is_running():
            start=time.monotonic()
            while not queue.empty():
                key=queue.get()
                if key==32:paused=not paused
                if key==ord('M'):
                    manual=not manual
                    if not manual:trial=Pick(model,data,paths[targets[current]])
                    print('Actuator sliders enabled' if manual else 'Replay',flush=True)
                if key==ord('C'):
                    with display.lock():
                        next_camera(display.cam, overview, closeup)
                choice=9 if key==ord('0') else key-ord('1')
                if key==ord('R') or 0<=choice<len(targets):
                    if key!=ord('R'):current=choice
                    manual=paused=False
                    trial=Pick(model,data,paths[targets[current]])
                    print('Target',targets[current],flush=True)
            if not paused and manual:
                for _ in range(8):trial.interaction.step()
            elif not paused and trial.k<trial.total_steps:
                for _ in range(8):
                    trial.step()
                    if trial.k==trial.total_steps:
                        print(json.dumps(trial.report(),ensure_ascii=False),flush=True)
                        break
            display.sync()
            delay=.016-(time.monotonic()-start)
            if delay>0:time.sleep(delay)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--target',default='Apple_002')
    parser.add_argument('--all',action='store_true')
    parser.add_argument('--sequence',nargs='+',metavar='APPLE')
    parser.add_argument('--viewer',action='store_true')
    parser.add_argument('--placement',type=Path,default=ROOT/'placement.json')
    parser.add_argument('--model',type=Path,default=ROOT/'scene.xml')
    parser.add_argument('--record',type=Path)
    parser.add_argument('--still',type=Path)
    parser.add_argument('--report',type=Path)
    parser.add_argument('--samples',type=Path)
    args=parser.parse_args()
    placement=json.loads(args.placement.read_text())
    paths=placement['paths']
    model=mj.MjModel.from_xml_path(str(args.model))
    if args.viewer:
        targets=[args.target,*[x for x in paths if x!=args.target]]
        results=ROOT/'validation.json'
        if results.exists():
            good={r['target'] for r in json.loads(results.read_text())['pick_trials'] if r['success']}
            targets=[x for x in targets if x in good or x==args.target]
        viewer(model,paths,targets[:10])
    elif args.sequence:
        result=sequence(model,placement,args.sequence)
        print(json.dumps(result,ensure_ascii=False),flush=True)
        if args.report:args.report.write_text(json.dumps(result,indent=2))
    else:
        reports=[]
        for name in (paths if args.all else [args.target]):
            report,samples=run(model,paths[name],args.record,args.still)
            print(json.dumps(report,ensure_ascii=False),flush=True)
            reports.append(report)
            if args.samples:args.samples.write_text(json.dumps(samples,indent=2))
        if args.report:args.report.write_text(json.dumps(reports,indent=2))

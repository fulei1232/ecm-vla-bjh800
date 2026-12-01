"""Drive the collection trajectories in a persistent MuJoCo episode."""

from pathlib import Path
from types import SimpleNamespace
import json

import mujoco as mj
import numpy as np

import demo
import place_low
from collection_pilot import MANIFEST, OPEN_M, scene_model
from interaction import OrchardInteraction
from orchard_background import add_orchard, set_view
from scan import BASKET, HALF, HEIGHT, REST, evaluate

from ideal_orchard import observed_slots


class CloseVeto(Exception):
    pass


class Orchard:
    def __init__(self, repo, run, setting, frame, next_instruction):
        self.frame, self.next_instruction = frame, next_instruction
        self.setting = setting
        layout = json.loads((run/'fixed-trajectories.json').read_text())
        self.paths, self.routes = layout['item_paths'], layout['transit_routes']
        self.poses = {name:np.asarray(q) for name,q in layout['poses'].items()}
        self.slots = observed_slots(setting)
        self.centers = {slot['id']:np.array(slot['anchor_std_m']) for slot in self.slots}
        args = SimpleNamespace(orchard=repo/'cache/memharvest_v33/simulation/mujoco_orchard',
                               eg2=repo/'fruit_picking/assets/rm75b_eg2/rm75b_eg2.urdf')
        self.all_apples = list(MANIFEST['apples'])
        model, active = scene_model(args, setting, {fruit['id']:fruit for fruit in self.all_apples},
                                    textures=run/'maturity-preview', wrist_housing=True,
                                    edit_spec=lambda spec:add_orchard(spec,run/'orchard-ground.png',self.all_apples))
        MANIFEST['apples'] = [fruit for fruit in self.all_apples if fruit['id'] in active]
        demo.JAW_OPEN = OPEN_M
        self.model = model
        self.data = mj.MjData(model)
        self.arm = [model.joint(f'joint_{i}').qposadr.item() for i in range(1,8)]
        self.jaws = [model.joint(f'jaw_{s}').qposadr.item() for s in ('left','right')]
        self.act_arm = [model.actuator(f'servo_joint_{i}').id for i in range(1,8)]
        self.act_jaws = [model.actuator(f'jaw_{s}_motor').id for s in ('left','right')]
        self.data.qpos[self.arm] = REST
        self.data.qpos[self.jaws] = OPEN_M
        self.data.ctrl[self.act_arm] = REST
        self.data.ctrl[self.act_jaws] = OPEN_M
        self.site = model.site('TCP').id
        self.environment = model.camera('environment_rgbd').id
        self.wrist = model.camera('wrist_rgb').id
        set_view(model,self.environment,json.loads((run/'environment-camera.json').read_text()))
        mj.mj_forward(model,self.data)
        self.dt = model.opt.timestep
        self.cycle = 0
        self.trials = []
        self.frame_every = round(.1/self.dt)
        self.renderer = mj.Renderer(model,height=480,width=640)
        try:
            self.wrist_renderer = mj.Renderer(model,height=360,width=360)
        except Exception:
            self.renderer.close()
            raise

    def close(self):
        self.wrist_renderer.close()
        self.renderer.close()
        MANIFEST['apples'] = self.all_apples

    def draw(self,data):
        self.renderer.update_scene(data,camera=self.environment)
        env = self.renderer.render()
        self.wrist_renderer.update_scene(data,camera=self.wrist)
        wrist = self.wrist_renderer.render()
        self.frame(env,wrist)

    def initial_observation(self):
        return self.slots

    def occupancy(self):
        # In this demo the observation adapter reads simulated stem state by calibrated slot.
        return {id:'occupied' if self.data.eq_active[self.model.equality('stem_'+id).id] else 'vacant'
                for id in self.centers}

    def scan(self):
        return dict(cycle=self.cycle, occupancy=self.occupancy(), basket=self.basket())

    def basket(self):
        inside = []
        for id,state in self.occupancy().items():
            pos = self.data.xpos[self.model.body(id).id]
            if state=='vacant' and np.all(np.abs(pos[:2]-BASKET[:2]) < HALF) and BASKET[2] < pos[2] < BASKET[2]+HEIGHT:
                inside.append(id)
        return inside

    def home(self):
        if np.max(np.abs(self.data.qpos[self.arm]-REST)) >= .05:
            raise RuntimeError('回位核验失败')

    def hold_rest(self,steps):
        self.home()
        for _ in range(steps):
            mj.mj_step(self.model,self.data)
        self.draw(self.data)

    def pick(self, target, cycle, close_guard):
        self.cycle = cycle
        world = self
        result = {}
        observation = {}
        moves = []
        old_basket = set(self.basket())

        class Observed(OrchardInteraction):
            def __init__(self, model, data):
                mj.mj_copyData(data,model,world.data)
                super().__init__(model,data)
                world.data = data
                self.readings = 0

            def step(self):
                if len(moves)==0 or self.readings % world.frame_every == 0:
                    world.draw(self.data)
                if not observation.get('reversing'):
                    moves.append(self.data.ctrl[world.act_arm].copy())
                self.readings += 1
                return super().step()

        class GuardedPick(demo.Pick):
            def step(self):
                if 'approached' not in observation and self.k*self.dt >= 2.12:
                    p = self.d.site_xpos[self.site]
                    nearest = sorted((float(np.linalg.norm(p-center)),id)
                                     for id,center in world.centers.items()
                                     if world.occupancy()[id]=='occupied')
                    first, id = nearest[0]
                    second = nearest[1][0] if len(nearest)>1 else 1.0
                    observation.update(approached=id,nearest_m=first,second_m=second)
                    if not close_guard(target,id,first,second):
                        raise CloseVeto(self)
                return super().step()

        try:
            result = evaluate(self.model,self.paths[target],self.routes[target],self.poses,GuardedPick,Observed,OPEN_M)
        except CloseVeto as stopped:
            interaction = stopped.args[0].interaction
            observation['reversing'] = True
            self.data.ctrl[self.act_jaws] = OPEN_M
            for arm_control in reversed(moves):
                self.data.ctrl[self.act_arm] = arm_control
                interaction.step()
            for _ in range(round(.6 / self.dt)):
                interaction.step()
            result = dict(veto=True, success=False)
        except place_low.PlacementPathUnavailable as error:
            # The arm reaches rest before the basket descent planner runs.
            self.home()
            self.data.ctrl[self.act_jaws] = OPEN_M
            for _ in range(round(.6 / self.dt)):
                mj.mj_step(self.model,self.data)
            result = dict(placement_error=str(error),success=False)
        self.draw(self.data)
        self.trials.append(dict(target=target,cycle=cycle,**{k:v for k,v in result.items() if k!='target'}))

        def event(index,kind,**values):
            return dict(type=kind,cycle=cycle,event_id=f'{cycle}/{index}',**values)

        if observation:
            yield event(1,'APPROACH_ID',id=observation['approached'],nearest_m=observation['nearest_m'],
                        second_m=observation['second_m'])
        if not result.get('veto'):
            yield event(2,'GRASP_CLOSE')
        arrivals = sorted(set(self.basket()) - old_basket)
        if result.get('held_at_release') or result.get('controlled_touchdown'):
            yield event(3,'HOLD_CONFIRMED',source='simulated finger contact')
            yield event(4,'RELEASE',in_basket=target in arrivals)
        elif target in result.get('detached',[]):
            yield event(3,'HOLD_FAILED',reason='controlled placement unconfirmed')
        else:
            yield event(3,'HOLD_FAILED')
        yield event(5,'BASKET_OBSERVED',arrivals=arrivals)
        if instruction:=self.next_instruction():
            yield event(6,'INSTRUCTION_UPDATE',instruction=instruction)

"""Deterministic ideal-executor simulator for Harness integration tests.

Perception and gripper receipts are synthetic here. Truth is retained by the judge.
"""

from copy import deepcopy


class IdealOrchard:
    def __init__(self, slots, fault=None):
        self.slots = deepcopy(slots)
        self.occupancy = {s['id']: 'occupied' for s in slots}
        self.basket = []
        self.fault, self.used_fault = fault, False
        self.cycle = 0
        self.scan_count = 0
        self.uncertain_id = None
        self.actual_pick_calls = 0
        self.held_rest_steps = 0

    def initial_observation(self):
        return deepcopy(self.slots)

    def home(self):
        return None

    def hold_rest(self, steps):
        self.held_rest_steps += steps

    def pick(self, target, cycle, close_guard):
        self.cycle, self.scan_count = cycle, 0
        self.actual_pick_calls += 1
        fault = self.fault if not self.used_fault or self.fault == 'always_miss' else None
        self.used_fault = True
        other = next((s['id'] for s in self.slots if s['id'] != target and self.occupancy[s['id']]=='occupied'), None)
        index = 0

        def event(kind, **values):
            nonlocal index
            index += 1
            return dict(type=kind, cycle=cycle, event_id=f'{cycle}/{index}', **values)

        approached = other if fault == 'veto' and other else target
        yield event('APPROACH_ID', id=approached)
        if not close_guard(target, approached, .025, .10):
            yield event('HOLD_FAILED')
            return
        yield event('GRASP_CLOSE')
        if fault in ('miss','always_miss','timeout'):
            yield event('SKILL_TIMEOUT' if fault=='timeout' else 'HOLD_FAILED')
            return
        if self.occupancy[target] != 'occupied':
            yield event('HOLD_FAILED')
            return
        actual = other if fault == 'wrong' and other else target
        yield event('HOLD_CONFIRMED')
        self.occupancy[actual] = 'vacant'
        if fault == 'drop':
            yield event('HOLD_LOST')
            yield event('RELEASE', in_basket=True)
            return
        self.basket.append(actual)
        release = event('RELEASE', in_basket=True)
        yield release
        if fault == 'duplicate':
            yield release
        if fault == 'windfall' and other:
            self.occupancy[other] = 'vacant'
        if fault in ('uncertain','arbitrate'):
            self.uncertain_id = target
        if fault == 'update':
            yield event('INSTRUCTION_UPDATE', instruction='接下来再摘一个最大的。')

    def scan(self):
        self.scan_count += 1
        occupancy = dict(self.occupancy)
        evidence = {}
        if self.uncertain_id:
            occupancy[self.uncertain_id] = 'uncertain'
            evidence = dict(id=self.uncertain_id, observation='遮挡严重，无法判断果位是否空缺')
            if self.fault == 'arbitrate':
                evidence['observation'] = '补充复扫已清楚看到该果位后方的树枝，该果位已空'
        return dict(cycle=self.cycle, occupancy=occupancy, evidence=evidence)

    def truth(self):
        return dict(basket=list(self.basket), occupancy=dict(self.occupancy))


def observed_slots(scene):
    return [dict(id=s['id'], diameter_mm=s['diameter_mm'], ripeness_score=s['ripeness_score'],
                 height_m=s['center_m'][2], scarred=False, anchor_std_m=s['center_m'],
                 visible_ratio=1.0, checkable_now=True)
            for s in scene['slots'] if s['present']]

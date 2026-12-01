"""Task-level orchestration using only compiler outputs, observations and receipts."""

from copy import deepcopy
from dataclasses import asdict

from harness.compiler import CompilationError, needs_defect_inspection
from harness.memory import Memory
from harness.specification import solve_groups
from harness.verify import Verdict, verify, veto_close


class Harness:
    def __init__(self, compiler, executor, journal):
        self.compiler, self.executor, self.journal = compiler, executor, journal
        self.memory = None
        self.delivered = []
        self.cycles = 0
        self.retries = 0
        self.version = 0
        self.reports = []
        if hasattr(executor, 'recovery_advisor'):
            executor.recovery_advisor = getattr(compiler, 'diagnose_failure', None)

    def inspect_defects_if_needed(self, text):
        if not needs_defect_inspection(text) or not hasattr(self.compiler, 'inspect_defects'):
            return
        crops = self.memory.evidence_crops(available=True, unchecked_only=True)
        if not crops:
            return
        verdicts = self.compiler.inspect_defects(crops, instruction=text)
        self.journal.append('DEFECT_INSPECTION', version=self.version, results=verdicts)
        for slot_id, verdict in verdicts.items():
            self.memory.patch('vlm', slot_id, defects=verdict)

    def compile(self, text, *, after_pick=False):
        self.version += 1
        self.journal.append('COMPILING', version=self.version, instruction=text)
        try:
            self.inspect_defects_if_needed(text)
            spec = self.compiler.compile(text, self.memory.table(available=True), after_pick=after_pick)
        except CompilationError as error:
            self.journal.append('COMPILATION_REJECTED', error=str(error), version=self.version)
            raise
        self.journal.append('SPEC_ACCEPTED', version=self.version, instruction=text, spec=spec)
        return spec

    def goal(self, spec):
        queues, _ = solve_groups(spec, self.memory.table(available=True))
        result = []
        for group, queue in zip(spec['groups'], queues, strict=True):
            strict_ids = (list(queue)
                          if group.get('rank') and not group.get('ids') and not group.get('relax_where')
                          and group.get('mode', 'exact') == 'exact' and group.get('count') != 'all'
                          else None)
            result.append(dict(spec=deepcopy(group), required=len(queue) if group['count']=='all' else group['count'],
                               delivered=[], strict_ranked_ids=strict_ids))
        return result

    def next_target(self, groups, spec):
        reduced = []
        mapping = []
        all_ids = {row['id'] for row in self.memory.table(available=True)}
        for i, group in enumerate(groups):
            count = group['required'] - len(group['delivered'])
            if count <= 0:
                continue
            item = deepcopy(group['spec'])
            item['count'] = count
            # Explicit IDs (and strict superlative ranked IDs like 'largest') never fall back to lower-ranked fruits.
            locked_ids = item['ids'] or group.get('strict_ranked_ids')
            if locked_ids:
                item['ids'] = [id for id in locked_ids if id in all_ids]
                if not item['ids']:
                    continue
            reduced.append(item)
            mapping.append(i)
        excluded = [id for id in spec['exclude_ids'] if id in all_ids]
        queues, _ = solve_groups(dict(groups=reduced, exclude_ids=excluded), self.memory.table(available=True))
        for queue, group_index in zip(queues, mapping, strict=True):
            if queue:
                return queue[0], group_index
        return None, None

    def close_guard(self, target, approached, nearest_m, second_m):
        blocked = veto_close(target, approached, nearest_m, second_m)
        if blocked:
            self.journal.append('CLOSE_VETO', target=target, approached=approached,
                                nearest_m=nearest_m, second_m=second_m, cycle=self.cycles)
        return not blocked

    def receipt(self, target):
        held = lost = released = release_seen = timed_out = False
        placement_blocked = False
        approached = None
        basket_arrivals = None
        update = None
        seen = {}
        detached = False
        config = getattr(self.executor, 'recovery_config', None)
        require_detach = config is not None and config.detach
        self._observed_detached = False
        for event in self.executor.pick(target, self.cycles, self.close_guard):
            if event['cycle'] != self.cycles:
                raise ValueError('Stale executor event')
            event_id = event['event_id']
            if event_id in seen:
                if seen[event_id] != event:
                    raise ValueError('Conflicting executor event with the same ID')
                continue
            seen[event_id] = deepcopy(event)
            self.journal.append('EXECUTOR_EVENT', event=event)
            kind = event['type']
            if kind == 'APPROACH_ID':
                approached = event['id']
            elif kind == 'HOLD_CONFIRMED':
                held = True
            elif kind == 'DETACH_CONFIRMED':
                detached = True
                self._observed_detached = True
            elif kind == 'HOLD_LOST':
                lost = True
            elif kind == 'RELEASE':
                release_seen = True
                released = held and not lost and event.get('in_basket') is True and (detached or not require_detach)
            elif kind == 'BASKET_LOAD_CONFIRMED':
                released = release_seen and held and not lost and (detached or not require_detach)
            elif kind == 'BASKET_OBSERVED':
                basket_arrivals = event['arrivals']
                if not isinstance(basket_arrivals, list) or any(
                    not isinstance(id, str) or id not in self.memory.nodes for id in basket_arrivals
                ):
                    raise ValueError('Invalid basket observation')
            elif kind == 'SKILL_TIMEOUT':
                timed_out = True
            elif kind == 'PLACEMENT_BLOCKED':
                placement_blocked = True
            elif kind == 'INSTRUCTION_UPDATE':
                update = event['instruction']
        basket = bool(held and not lost and released) if basket_arrivals is None else bool(basket_arrivals)
        self.journal.append('BASKET_CONFIRMED' if basket else 'NO_BASKET_RECEIPT', cycle=self.cycles)
        if placement_blocked:
            return approached, basket, timed_out, update, basket_arrivals, True
        self.executor.home()
        if hasattr(self.executor, '_at_rest') and not self.executor._at_rest():
            self.journal.append('HOME_FAILED', cycle=self.cycles)
        else:
            self.journal.append('AT_REST', cycle=self.cycles)
        return approached, basket, timed_out, update, basket_arrivals, False

    def read_scan(self):
        observation = self.executor.scan()
        if observation['cycle'] != self.cycles:
            raise ValueError('Stale scan')
        occupancy = observation['occupancy']
        if not occupancy.keys() <= self.memory.nodes.keys():
            raise ValueError('Scan contains unknown fruit IDs')
        if any(value not in ('occupied','vacant','uncertain') for value in occupancy.values()):
            raise ValueError('Invalid occupancy state')
        if 'basket' in observation:
            basket = observation['basket']
            if not isinstance(basket, list) or any(
                not isinstance(id,str) or id not in self.memory.nodes for id in basket
            ) or len(set(basket)) != len(basket):
                raise ValueError('Invalid basket inventory')
        return observation

    def basket_discrepancy(self, observation, expected):
        if 'basket' not in observation:
            return set()
        actual = set(observation['basket'])
        difference = actual ^ expected
        if difference:
            self.journal.append('BASKET_INCONSISTENT', cycle=self.cycles,
                                expected=sorted(expected), observed=sorted(actual))
        return difference

    def verify_cycle(self, target, approached, basket, timed_out, before, basket_arrivals):
        observation = self.read_scan()
        vacant = {id for id in before if observation['occupancy'].get(id) == 'vacant'}
        uncertain = {id for id in before if observation['occupancy'].get(id, 'uncertain') == 'uncertain'}
        verdict = verify(target, approached, basket, vacant, uncertain, timed_out=timed_out,
                         basket_arrivals=basket_arrivals)
        if verdict.next_action == 'rescan':
            observation = self.read_scan()
            vacant = {id for id in before if observation['occupancy'].get(id) == 'vacant'}
            uncertain = {id for id in before if observation['occupancy'].get(id, 'uncertain') == 'uncertain'}
            verdict = verify(target, approached, basket, vacant, uncertain, rescanned=True,
                             timed_out=timed_out, basket_arrivals=basket_arrivals)
        if verdict.next_action == 'arbitrate':
            try:
                answer = self.compiler.arbitrate(target, observation.get('evidence', {}))
            except CompilationError:
                answer = None
            self.journal.append('ARBITRATION', target=target, answer=answer, cycle=self.cycles)
            verdict = verify(target, approached, basket, vacant, uncertain,
                             vlm_confirmed_vacancy=answer, timed_out=timed_out)
        if basket_arrivals is not None and self.basket_discrepancy(
            observation, set(self.delivered) | set(basket_arrivals)
        ):
            verdict = Verdict('unverified', confidence='low')
        config = getattr(self.executor, 'recovery_config', None)
        if config is not None and config.cautious_memory and not verdict.delivered:
            if target in vacant and not self._observed_detached:
                # Even repeated absence does not prove a drop: swinging fruit and
                # occlusion can move a still-attached fruit outside the old anchor.
                verdict = Verdict('unverified', confidence='low')
        self.journal.append('SCAN', cycle=self.cycles, observation=observation)
        self.journal.append('VERDICT', cycle=self.cycles, target=target, verdict=asdict(verdict))
        return verdict, vacant, uncertain

    def run(self, instruction):
        self.executor.home()
        self.memory = Memory(self.executor.initial_observation(), self.journal)
        try:
            spec = self.compile(instruction)
        except CompilationError:
            return self.finish([], 'rejected')
        groups = self.goal(spec)
        unverified = []
        wrong = []
        for _ in range(2 * len(self.memory.nodes) + 4):
            target, group_index = self.next_target(groups, spec)
            if target is None:
                break
            if self.memory.nodes[target]['attempts'] and self.retries >= 3:
                self.memory.patch('harness', target, status='exhausted')
                continue
            if self.memory.nodes[target]['attempts'] and hasattr(self.executor, 'refresh_target'):
                refreshed = self.executor.refresh_target(target)
                self.journal.append('TARGET_REOBSERVED', target=target, result=refreshed)
                for sid, values in refreshed['updates'].items():
                    self.memory.patch('perception', sid, **values)
                if not refreshed['ok']:
                    self.memory.patch('perception', target, checkable_now=False)
                    self.memory.patch('harness', target, status='unverified')
                    unverified.append(target)
                    break
            before = {n['id'] for n in self.memory.table() if n['status']=='attached'}
            if self.memory.nodes[target]['attempts']:
                self.retries += 1
            self.cycles += 1
            self.memory.patch('harness', target, attempts=self.memory.nodes[target]['attempts'] + 1)
            if hasattr(self.executor, 'recovery_config'):
                self.executor._retry_budget_remaining = self.memory.nodes[target]['attempts'] < 2 and self.retries < 3
            self.journal.append('PICK_DISPATCHED', target=target, group=group_index,
                                cycle=self.cycles, version=self.version)
            approached, basket, timeout, update, basket_arrivals, blocked = self.receipt(target)
            if blocked:
                unverified.append(target)
                self.memory.patch('harness', target, status='unverified')
                self.journal.append('EXECUTION_STOPPED', reason='placement_blocked', cycle=self.cycles)
                return self.finish(groups, 'blocked', unverified, wrong)
            verdict, vacant, uncertain = self.verify_cycle(target, approached, basket, timeout, before,
                                                           basket_arrivals)
            if verdict.delivered:
                actual = verdict.delivered
                if actual not in self.delivered:
                    self.delivered.append(actual)
                    self.memory.patch('harness', actual, status='delivered', picked_order=len(self.delivered))
                if verdict.status == 'delivered':
                    groups[group_index]['delivered'].append(actual)
                else:
                    wrong.append(actual)
            for id in vacant - {verdict.delivered}:
                config = getattr(self.executor, 'recovery_config', None)
                if config is not None and config.cautious_memory and (id != target or not self._observed_detached):
                    self.memory.patch('harness', id, status='unverified')
                    self.memory.patch('perception', id, checkable_now=False)
                    unverified.append(id)
                else:
                    self.memory.patch('harness', id, status='dropped' if id == target else 'lost')
            if verdict.status == 'unverified':
                unverified.append(target)
                self.memory.patch('harness', target, status='unverified')
            for id in uncertain - {verdict.delivered}:
                if id != target:
                    self.memory.patch('perception', id, checkable_now=False)
                    # Do not claim collateral safety while observation is unresolved.
                    # Unverified is explicitly different from lost/dropped.
                    self.memory.patch('harness', id, status='unverified')
                    unverified.append(id)
            if not getattr(self.executor, 'retry_allowed', True) and not verdict.delivered:
                self.memory.patch('harness', target, status='exhausted')
            if verdict.status == 'wrong_fruit' or unverified:
                # Resolve an unexpected or unverified delivery before dispatching more fruit.
                self.journal.append('EXECUTION_STOPPED', reason='unverified' if unverified else verdict.status,
                                    cycle=self.cycles)
                break
            if update:
                self.reports.append(self.settlement(groups, unverified, wrong, 'superseded'))
                self.journal.append('INSTRUCTION_UPDATE', instruction=update, version=self.version)
                try:
                    spec = self.compile(update, after_pick=True)
                except CompilationError:
                    return self.finish([], 'rejected')
                groups = self.goal(spec)
                unverified, wrong = [], []
        self.executor.home()
        self.executor.hold_rest(40)
        self.journal.append('REST_HELD', steps=40)
        unverified.extend(self.basket_discrepancy(self.read_scan(),set(self.delivered)))
        if hasattr(self.executor, 'recovery_config') and hasattr(self.executor, '_at_rest') and not self.executor._at_rest():
            self.journal.append('EXECUTION_STOPPED', reason='return_not_confirmed', cycle=self.cycles)
            return self.finish(groups, 'blocked', unverified, wrong)
        return self.finish(groups, 'finished', unverified, wrong)

    def settlement(self, groups, unverified, wrong, state):
        constraints = []
        for index, group in enumerate(groups):
            got, expected = len(group['delivered']), group['required']
            acceptable = got <= expected if group['spec']['mode']=='at_most' else got == expected
            status = 'satisfied' if acceptable else 'violated'
            if unverified and not acceptable:
                status = 'unverified'
            constraints.append(dict(group=index, required=expected, delivered=list(group['delivered']),
                                    deficit=max(0,expected-got), status=status))
        return dict(version=self.version, state=state, constraints=constraints,
                    unverified=sorted(set(unverified)), wrong_fruit=wrong,
                    success=state=='finished' and bool(constraints) and not unverified and not wrong
                        and all(c['status']=='satisfied' for c in constraints))

    def finish(self, groups, state, unverified=(), wrong=()):
        report = self.settlement(groups, list(unverified), list(wrong), state)
        report.update(delivered=list(self.delivered), attempts=self.cycles, retries=self.retries,
                      previous_instructions=self.reports)
        self.journal.append('SETTLEMENT', report=report)
        return report

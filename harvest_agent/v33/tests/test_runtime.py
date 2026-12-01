import ast
import json
from pathlib import Path
import tempfile
import unittest

from harness.compiler import Compiler, CompilationError, instruction_template, validate_spec
from harness.memory import Journal, Memory
from harness.runtime import Harness
from ideal_orchard import IdealOrchard


def spec(count=2, **extra):
    group=dict(count=count,mode='exact',where=[],rank=[],ids=[],relax_where=[])
    group.update(extra)
    return dict(groups=[group],exclude_ids=[])


SLOTS=[dict(id=str(i),diameter_mm=50+4*i,ripeness_score=i%3,height_m=.4+i*.05,scarred=False)
       for i in range(1,6)]


class Backend:
    def __init__(self, data=None):
        self.data=data or spec()

    def generate(self, messages, schema):
        if 'vacant' in schema.get('properties',{}):
            return '{"vacant":null}'
        if '接下来' in messages[-1]['content']:
            return json.dumps(spec(1,rank=[dict(field='diameter_mm',direction='desc')]))
        return json.dumps(self.data)


class RuntimeTests(unittest.TestCase):
    def play(self,fault=None,compiled=None,instruction='摘两个。'):
        with tempfile.TemporaryDirectory() as folder:
            journal=Journal(Path(folder)/'events.jsonl')
            world=IdealOrchard(SLOTS,fault)
            harness=Harness(Compiler(Backend(compiled)),world,journal)
            report=harness.run(instruction)
            journal.close()
            self.assertEqual(Memory.replay(journal.path),harness.memory.nodes)
            self.assertLessEqual(report['retries'],3)
            self.assertTrue(all(s['attempts'] <= 2 for s in harness.memory.nodes.values()))
            return report, world

    def test_miss_timeout_drop_windfall_and_duplicate_receipts(self):
        for fault in (None,'miss','timeout','drop','windfall','duplicate','veto'):
            with self.subTest(fault=fault):
                report,world=self.play(fault)
                self.assertTrue(report['success'],report)
                self.assertEqual(report['delivered'],world.basket)
                self.assertEqual(len(world.basket),2)
                self.assertEqual(world.held_rest_steps,40)

    def test_wrong_and_uncertain_never_claim_success(self):
        for fault in ('wrong','uncertain','always_miss'):
            report,world=self.play(fault)
            self.assertFalse(report['success'])
            self.assertTrue(set(report['delivered']) <= set(world.basket))
            if fault != 'always_miss':
                self.assertEqual(world.actual_pick_calls,1)
                self.assertEqual(len(world.basket),1)

    def test_basket_arrival_satisfies_quota_even_without_release_receipt(self):
        class RoughPlacement(IdealOrchard):
            def pick(self, target, cycle, guard):
                before = set(self.basket)
                for event in super().pick(target, cycle, guard):
                    if event['type'] not in ('HOLD_CONFIRMED', 'RELEASE'):
                        yield event
                yield dict(type='BASKET_OBSERVED', cycle=cycle, event_id=f'{cycle}/basket',
                           arrivals=sorted(set(self.basket) - before))

        with tempfile.TemporaryDirectory() as folder:
            journal = Journal(Path(folder)/'events.jsonl')
            green = dict(field='ripeness_score', op='eq', value=0)
            slots = [slot | dict(ripeness_score=0) for slot in SLOTS[:2]]
            world = RoughPlacement(slots)
            try:
                report = Harness(Compiler(Backend(spec(1, where=[green]))), world, journal).run('摘一个青的')
            finally:
                journal.close()
            self.assertTrue(report['success'])
            self.assertEqual(report['delivered'], ['1'])
            self.assertEqual(world.basket, ['1'])
            self.assertEqual(world.actual_pick_calls, 1)

    def test_instruction_update_uses_remaining_memory(self):
        report,world=self.play('update')
        self.assertTrue(report['success'])
        self.assertEqual(report['version'],2)
        self.assertEqual(world.basket,['1','5'])
        self.assertEqual(len(report['previous_instructions']),1)

    def test_free_choice_reserves_a_later_named_slot(self):
        compiled = spec(1)
        compiled['groups'].append(spec(1, ids=['1'])['groups'][0])
        with tempfile.TemporaryDirectory() as folder:
            journal = Journal(Path(folder)/'events.jsonl')
            world = IdealOrchard(SLOTS)
            try:
                report = Harness(Compiler(Backend(compiled)),world,journal).run('先随便摘一个，再摘1号。')
            finally:
                journal.close()
            self.assertTrue(report['success'])
            self.assertEqual(world.basket,['2','1'])

    def test_missing_green_is_a_deficit_even_if_model_substitutes(self):
        board = [slot | dict(ripeness_score=1) for slot in SLOTS]
        half = spec(1, where=[dict(field='ripeness_score',op='eq',value=1)])
        with tempfile.TemporaryDirectory() as folder:
            journal = Journal(Path(folder)/'events.jsonl')
            world = IdealOrchard(board)
            try:
                report = Harness(Compiler(Backend(half)),world,journal).run('摘一个青的')
            finally:
                journal.close()
            self.assertEqual(world.actual_pick_calls,0)
            self.assertFalse(report['success'])
            self.assertEqual(report['constraints'][0]['deficit'],1)

    def test_named_unknown_does_not_dispatch_and_valid_name_is_enforced(self):
        board = [slot | dict(id=f'Apple_{int(slot["id"]):03d}') for slot in SLOTS]
        compiler = Compiler(Backend())
        with self.assertRaisesRegex(CompilationError,'999'):
            compiler.compile('只摘Apple_999。',board)
        self.assertEqual(compiler.calls[0]['kind'],'rejected_reference')
        with self.assertRaises(CompilationError):
            validate_spec(json.dumps(spec(1)),board,'只摘Apple_002。')
        good = spec(1,ids=['Apple_002'])
        self.assertEqual(validate_spec(json.dumps(good),board,'只摘2号。'),good)

    def test_keep_highest_and_pick_the_entire_remainder(self):
        first_guess = spec(1) | dict(exclude_ids=['5'])
        compiler = Compiler(Backend(first_guess))
        accepted = compiler.compile('最上面的别动，剩下全摘了。',SLOTS)
        self.assertEqual(accepted,spec('all') | dict(exclude_ids=['5']))
        self.assertEqual(compiler.calls[-1]['kind'],'template_fallback')

    def test_global_stop_bypasses_a_model_that_would_dispatch(self):
        compiler = Compiler(Backend(spec('all')))
        for text in ('等一下，这一棵先完全不采。', '今天这棵先不摘了。'):
            self.assertEqual(compiler.compile(text,SLOTS),spec(0))
            self.assertEqual(compiler.calls[-1]['kind'],'stop_command')
        for update in ('后面别继续采了，当前这一颗结束就停。',
                       '这一颗放好就结束，剩下的一个也不要。',
                       '放好手里这颗，后面别再采了。'):
            self.assertIsNone(instruction_template(update,SLOTS))
            self.assertEqual(compiler.compile(update,SLOTS,after_pick=True),spec(0))
            self.assertEqual(compiler.calls[-1]['kind'],'stop_command')

    def test_ordinal_order_and_joined_exclusions(self):
        board = [slot | dict(id=f'Apple_{int(slot["id"]):03d}') for slot in SLOTS]
        reverse = instruction_template('把5号作为第二颗，第一颗摘3号。',board)
        self.assertEqual(reverse,spec(2,ids=['Apple_003','Apple_005']))
        exclude = instruction_template('4号和5号留下来，剩下的全摘。',board)
        self.assertEqual(exclude,spec('all') | dict(exclude_ids=['Apple_004','Apple_005']))

    def test_simple_templates_do_not_drop_additional_constraints(self):
        self.assertIsNone(instruction_template('青果里最大的摘一颗，有疤的别摘。',SLOTS))
        self.assertIsNone(instruction_template('直径不小于50也不超过58毫米的都要。',SLOTS))
    def test_conflicting_duplicate_receipts_stop_dispatch(self):
        class Conflicting(IdealOrchard):
            def pick(self, target, cycle, guard):
                for event in super().pick(target, cycle, guard):
                    yield event
                    if event['type'] == 'RELEASE':
                        yield event | dict(in_basket=False)
        with tempfile.TemporaryDirectory() as folder:
            journal = Journal(Path(folder)/'events.jsonl')
            world = Conflicting(SLOTS)
            try:
                with self.assertRaisesRegex(ValueError,'Conflicting executor event'):
                    Harness(Compiler(Backend()),world,journal).run('摘两个。')
            finally:
                journal.close()
            self.assertEqual(world.actual_pick_calls,1)

    def test_later_basket_inventory_loss_stops_picking(self):
        class Loss(IdealOrchard):
            def pick(self, target, cycle, guard):
                before = set(self.basket)
                yield from super().pick(target, cycle, guard)
                arrivals = sorted(set(self.basket)-before)
                if cycle == 2:
                    self.basket.pop(0)
                yield dict(type='BASKET_OBSERVED', cycle=cycle, event_id=f'{cycle}/basket', arrivals=arrivals)

            def scan(self):
                return super().scan() | dict(basket=list(self.basket))
        with tempfile.TemporaryDirectory() as folder:
            journal = Journal(Path(folder)/'events.jsonl')
            world = Loss(SLOTS)
            try:
                report = Harness(Compiler(Backend(spec(3))),world,journal).run('摘三个。')
            finally:
                journal.close()
            self.assertFalse(report['success'])
            self.assertEqual(world.actual_pick_calls,2)
            self.assertIn('1',report['unverified'])
            self.assertIn('BASKET_INCONSISTENT',journal.path.read_text())

    def test_deficit_and_groups(self):
        report,world=self.play(compiled=spec(6),instruction='摘六个。')
        self.assertFalse(report['success'])
        self.assertEqual(report['constraints'][0]['deficit'],1)
        mixed=spec(1,rank=[dict(field='diameter_mm',direction='desc')])
        mixed['groups'].append(spec(1,rank=[dict(field='diameter_mm',direction='asc')])['groups'][0])
        report,world=self.play(compiled=mixed,instruction='一个最大的，一个最小的。')
        self.assertTrue(report['success'])
        self.assertEqual(world.basket,['5','1'])

    def test_schema_and_field_ownership(self):
        for value in (spec(True),spec(2,ids=['unknown']),spec(2,where=[dict(field='scarred',op='ge',value=True)])):
            with self.assertRaises(CompilationError):
                validate_spec(json.dumps(value),SLOTS)
        with tempfile.TemporaryDirectory() as folder:
            j=Journal(Path(folder)/'events.jsonl')
            memory=Memory(SLOTS,j)
            with self.assertRaises(PermissionError):
                memory.patch('vlm','1',status='delivered')
            with self.assertRaises(PermissionError):
                memory.patch('perception','1',ripeness_score=2)
            with self.assertRaises(PermissionError):
                memory.patch('harness','1',attrs_frozen=False)
            j.close()

    def test_invalid_model_output_repair_and_narrow_template_fallback(self):
        class Invalid:
            def generate(self, messages, schema):
                return '{"groups":[],"exclude_ids":[]}'
        compiler=Compiler(Invalid())
        self.assertEqual(compiler.compile('摘两个。',SLOTS),spec())
        self.assertEqual(len(compiler.calls),3)
        with self.assertRaises(CompilationError):
            compiler.compile('按每颗树的病情挑一半',SLOTS)

    def test_global_exclusion_and_invented_threshold_are_repaired(self):
        with self.assertRaises(CompilationError):
            validate_spec(json.dumps(spec(1,rank=[dict(field='diameter_mm',direction='desc')])),
                          SLOTS,'摘一个最大的，有疤的别摘。')
        with self.assertRaises(CompilationError):
            validate_spec(json.dumps(spec(1,where=[dict(field='diameter_mm',op='gt',value=50)])),
                          SLOTS,'摘一个最大的。')
        valid = spec(1,where=[dict(field='scarred',op='eq',value=False)],
                     rank=[dict(field='diameter_mm',direction='desc')])
        self.assertEqual(validate_spec(json.dumps(valid),SLOTS,'摘一个最大的，有疤的别摘。'),valid)
        with self.assertRaises(CompilationError) as failure:
            validate_spec(json.dumps(spec(1,where=[dict(field='diameter_mm',op='gt',value=50)])),
                          SLOTS,'摘一个最大的，有疤的别摘。')
        self.assertIn('scarred',str(failure.exception))
        self.assertIn('diameter_mm',str(failure.exception))

    def test_stale_executor_receipts_are_rejected(self):
        class Stale(IdealOrchard):
            def pick(self,target,cycle,guard):
                yield dict(type='HOLD_CONFIRMED',cycle=cycle-1,event_id='stale')
        with tempfile.TemporaryDirectory() as folder:
            journal=Journal(Path(folder)/'events.jsonl')
            harness=Harness(Compiler(Backend()),Stale(SLOTS),journal)
            with self.assertRaisesRegex(ValueError,'Stale'):
                harness.run('摘两个。')
            journal.close()

    def test_other_uncertain_fruit_requires_resolution_before_more_picks(self):
        class Occluded(IdealOrchard):
            def scan(self):
                observation=super().scan()
                observation['occupancy']['5']='uncertain'
                return observation
        with tempfile.TemporaryDirectory() as folder:
            journal=Journal(Path(folder)/'events.jsonl')
            world=Occluded(SLOTS)
            report=Harness(Compiler(Backend()),world,journal).run('摘两个。')
            journal.close()
            self.assertFalse(report['success'])
            self.assertIn('5',report['unverified'])
            self.assertEqual(world.actual_pick_calls,1)

    def test_no_simulator_imports_in_harness(self):
        root=Path(__file__).parents[1]/'harness'
        for path in root.glob('*.py'):
            for node in ast.walk(ast.parse(path.read_text())):
                imports=[]
                if isinstance(node,ast.Import):
                    imports=[a.name for a in node.names]
                if isinstance(node,ast.ImportFrom):
                    imports=[node.module or '']
                self.assertFalse(any(x.split('.')[0] in ('mujoco','ideal_orchard','scan','interaction','demo') for x in imports),path)


if __name__=='__main__':
    unittest.main()

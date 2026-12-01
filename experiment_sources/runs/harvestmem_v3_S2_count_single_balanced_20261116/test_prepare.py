import collections
import ast
from pathlib import Path
import unittest
from prepare import category, balanced_indices
from analyze import rollout_metrics


class BalancedTests(unittest.TestCase):
    def test_stage_boundaries(self):
        row={'phase':'reach','n_picked_so_far':0,'grounded_subgoal':'pick'}
        self.assertEqual(category(row),'start')
        self.assertEqual(category({**row,'n_picked_so_far':1}),'continue')
        self.assertEqual(category({**row,'phase':'grasp'}),'manipulation')
        self.assertEqual(category({**row,'phase':'carry','n_picked_so_far':2,'grounded_subgoal':'return to rest and hold still'}),'stop')

    def test_equal_phase_mass_keeps_every_original_sample(self):
        groups={'start':[0,1],'continue':[2,3,4],'stop':[5,6],'manipulation':list(range(7,17))}
        rows=balanced_indices(groups)
        self.assertEqual(collections.Counter(b for _,b in rows),{b:10 for b in groups})
        self.assertEqual({i for i,_ in rows},set(range(17)))
        self.assertEqual(rows,balanced_indices(groups))

    def test_missing_stage_fails(self):
        with self.assertRaises(AssertionError):
            balanced_indices({'start':[],'continue':[1],'stop':[2],'manipulation':[3]})

    def test_probe_uses_start_continue_and_completed_count(self):
        tree=ast.parse(Path(__file__).with_name('phase_probe.py').read_text())
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='select_points')
        scope={}
        exec(compile(ast.Module(body=[node],type_ignores=[]),'phase_probe.py','exec'),scope)
        r={'actions':{t:None for t in range(30,340)},
           'grounded':{t:'return to rest and hold still' if t>=297 else 'pick' for t in range(340)}}
        gt=[{'phase':'reach','n_picked_so_far':0,'timestep':30},
            {'phase':'reach','n_picked_so_far':1,'timestep':164},
            {'phase':'approach','n_picked_so_far':0,'timestep':85,'fruit_distance':.007},
            {'phase':'approach','n_picked_so_far':1,'timestep':218,'fruit_distance':.001}]
        self.assertEqual(scope['select_points'](r,gt),[('start',30),('approach',85),('continue',164),('stop',297),('hold',324)])

    def test_rollout_metrics_keep_wind_and_robot_counts_separate(self):
        trace=[]
        for t in range(51):
            trace.append({'timestep':t,'tcp_pos':[0.1 if t>=35 else 0,0,0],
                'n_in_basket':int(t>=40)+int(t>=45),
                'fruits':[{'attached':True,'present':True,'wind_detached':True},
                          {'attached':t>=38,'present':True,'wind_detached':False},
                          {'attached':t>=43,'present':True,'wind_detached':False}]})
        result={'steps':50,'n_in_basket':2,'N':2,'reason':'finish_signal'}
        row=rollout_metrics(result,trace)
        self.assertEqual(row['first_departure_5cm_step'],35)
        self.assertEqual((row['first_basket_step'],row['second_basket_step']),(40,45))
        self.assertEqual(row['max_robot_picked'],2)
        self.assertFalse(row['premature_finish'])


if __name__=='__main__':unittest.main()

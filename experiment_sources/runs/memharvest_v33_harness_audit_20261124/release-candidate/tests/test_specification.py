import unittest

from harness.specification import solve


def group(count, **extra):
    return dict(count=count, mode='exact', where=[], rank=[], ids=[], relax_where=[]) | extra


class TestSpecification(unittest.TestCase):
    slots = [dict(id='1', ripeness_score=0, diameter_mm=50),
             dict(id='2', ripeness_score=1, diameter_mm=58),
             dict(id='3', ripeness_score=2, diameter_mm=66)]

    def test_groups_never_dispatch_an_excluded_or_duplicate_fruit(self):
        largest = [dict(field='diameter_mm', direction='desc')]
        spec = dict(groups=[group(1, rank=largest), group(1, rank=largest)], exclude_ids=['3'])
        self.assertEqual(solve(spec, self.slots), (['2', '1'], [0, 0]))

    def test_relax_only_after_eligible_primary_slots_run_out(self):
        primary = [dict(field='ripeness_score', op='eq', value=2)]
        fallback = [dict(field='ripeness_score', op='eq', value=1)]
        spec = dict(groups=[group(3, where=primary, relax_where=fallback)], exclude_ids=[])
        self.assertEqual(solve(spec, self.slots), (['3', '2'], [1]))

    def test_at_most_rejects_unknown_slot_but_has_no_quantity_deficit(self):
        spec = dict(groups=[group(3, ids=['2'], mode='at_most')], exclude_ids=[])
        self.assertEqual(solve(spec, self.slots), (['2'], [0]))
        spec['groups'][0]['ids'] = ['4']
        with self.assertRaisesRegex(ValueError, 'Unknown slot'):
            solve(spec, self.slots)

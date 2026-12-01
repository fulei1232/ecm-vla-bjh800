import unittest

from harness.verify import Verdict, verify, veto_close


class TestVerification(unittest.TestCase):
    def test_delivery_and_collateral(self):
        self.assertEqual(verify('T', 'T', True, {'T', 'X'}, []), Verdict('delivered', 'T', ('X',)))

    def test_vacancy_overrides_wrong_identity(self):
        self.assertEqual(verify('T', 'T', True, {'X'}, []), Verdict('wrong_fruit', 'X', confidence='low'))

    def test_uncertain_target_and_other_vacancy_trigger_rescan(self):
        self.assertEqual(verify('T', 'T', True, {'X'}, {'T'}).next_action, 'rescan')
        self.assertIsNone(verify('T', 'T', True, {'X'}, {'T'}, rescanned=True).next_action)

    def test_arbitration_requires_a_receipt_and_no_other_new_vacancy(self):
        self.assertEqual(verify('T', 'T', True, [], {'T'}).next_action, 'arbitrate')
        self.assertEqual(verify('T', 'T', True, [], {'T'}, vlm_confirmed_vacancy=True).delivered, 'T')
        self.assertEqual(verify('T', 'T', False, [], {'T'}, vlm_confirmed_vacancy=True).status, 'miss')

    def test_loss_and_close_veto(self):
        self.assertEqual(verify('T', 'T', False, {'T'}, []).status, 'dropped_or_lost')
        self.assertTrue(veto_close('T', 'X', 0.04, 0.09))
        self.assertFalse(veto_close('T', 'X', 0.04, 0.06))

    def test_basket_observation_reconciles_receipt_and_scan(self):
        self.assertEqual(verify('T', 'T', False, {'T'}, [], basket_arrivals=['T']).delivered, 'T')
        self.assertEqual(verify('T', 'T', True, {'T'}, [], basket_arrivals=[]).status, 'dropped_or_lost')
        self.assertEqual(verify('T', 'T', True, {'T', 'X'}, [],
                                basket_arrivals=['X']).status, 'wrong_fruit')
        self.assertEqual(verify('T', 'T', True, {'T', 'X'}, [],
                                basket_arrivals=['T', 'X']).status, 'unverified')

if __name__ == '__main__':
    unittest.main()

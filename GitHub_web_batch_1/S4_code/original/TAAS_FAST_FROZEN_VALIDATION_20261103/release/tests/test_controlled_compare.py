"""Physical parity, true nesting, exact history aggregation and budget tests."""
import copy
import itertools
import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
import numpy as np
from baseline_addons.policy import LatestMeasurementPolicy
from baseline_addons.fixed import FixedSBSEngine
from nm_taas_s4.lifetime.engine import LifetimeConfig
from nm_taas_s4.lifetime.objective import select_candidate
from controlled_compare.model import CoordinatePolicy, CoordinateSBSEngine, CoordinateSpace
from controlled_compare.search import Runner
from controlled_compare.run import delta, validate

ROOT = Path(__file__).resolve().parents[1]


class FullHistory(CoordinateSBSEngine):
    @staticmethod
    def memory_length(policy):
        return 6, False


class ControlledTests(unittest.TestCase):
    def test_shared_basis_equals_existing_mf(self):
        ids = tuple(range(31)); params = tuple(np.linspace(-1,1,31))
        a = LatestMeasurementPolicy(ids,params)
        b = CoordinatePolicy(ids,params)
        for length in range(7):
            for signs in itertools.product((-1,1),repeat=length):
                history = {'measurement_sign':signs,'actions':[]}
                np.testing.assert_array_equal(a.action(history,99),b.action(history,0))

    def test_history_zero_is_exact_nested_subspace(self):
        ids, params = (2,18,30,7), (.2,-.3,.7,.1)
        mf = CoordinatePolicy(ids,params)
        hist = CoordinatePolicy(ids+(31,47,60),params+(0.,0.,0.))
        for signs in ([],[1],[-1,1],[1,-1,1],[-1,-1,-1,1]):
            h={'measurement_sign':signs,'actions':[]}
            np.testing.assert_array_equal(mf.action(h,0),hist.action(h,500))

    def test_history_observation_timing_and_coordinate_independence(self):
        p=CoordinatePolicy((1,16,31,46),(1.,2.,3.,4.))
        for signs,expected in (([],0.),([1],.09),([1,-1],.06),([1,-1,1],.12)):
            a=p.action({'measurement_sign':signs,'actions':[]},100)
            self.assertAlmostEqual(a[0],expected)
            np.testing.assert_array_equal(a[1:],np.zeros(14))
        for bad in ({'measurement_sign':[1],'fidelity':.9},{'measurement_sign':[0]}):
            with self.assertRaises((ValueError,TypeError)):p.action(bad,0)

    def test_dictionary_nesting(self):
        a,b=CoordinateSpace('taas'),CoordinateSpace('taas_mf')
        self.assertEqual(set(a.allowed_blocks)-set(b.allowed_blocks),set(range(31,61)))
        self.assertEqual(a.depth_range,b.depth_range)

    def test_zero_matches_literal_standard(self):
        cfg=LifetimeConfig(N=12,half_rounds=6,unitary_implementation='structured_numpy',loss_implementation='scipy_sparse')
        a=FixedSBSEngine(cfg).evaluate(store_choi=False)
        b=CoordinateSBSEngine(cfg).evaluate(CoordinatePolicy((1,31,60),(0.,0.,0.)))
        self.assertLessEqual(delta(a,b),2e-10)
        self.assertNotIn('lts_reward',b['summary'])
        self.assertEqual(a['config'],b['config'])

    def test_structured_nonzero_equals_dense(self):
        cfg=LifetimeConfig(N=10,half_rounds=6,unitary_implementation='structured_numpy',loss_implementation='scipy_sparse')
        p=CoordinatePolicy((1,30,45,46),(.2,-.4,.3,.1))
        a=CoordinateSBSEngine(cfg).evaluate(p)
        b=CoordinateSBSEngine(replace(cfg,unitary_implementation='dense_reference')).evaluate(p)
        self.assertLessEqual(delta(a,b),2e-10)

    def test_aggregated_history_equals_full_born_history(self):
        cfg=LifetimeConfig(N=10,half_rounds=6,unitary_implementation='structured_numpy',loss_implementation='scipy_sparse')
        p=CoordinatePolicy((2,30,31,60),(.2,.3,-.4,.5))
        a=CoordinateSBSEngine(cfg).evaluate(p)
        b=FullHistory(cfg).evaluate(p)
        self.assertLessEqual(delta(a,b),2e-10)
        self.assertEqual(a['resource']['max_controller_states_used'],8)
        self.assertEqual(b['resource']['max_controller_states_used'],64)

    def test_complete_search_budget_and_resume(self):
        cfg=json.loads((ROOT/'configs/controlled_history_full24.json').read_text(encoding='utf-8'))
        validate(cfg)
        cfg=copy.deepcopy(cfg);cfg['memory']['N']=8;cfg['memory']['half_rounds']=4
        output=Path(os.environ['CONTROLLED_TEST_OUTPUT']);output.mkdir(parents=True,exist_ok=True)
        for method in ('taas_mf','taas'):
            folder=Path(tempfile.mkdtemp(prefix=method+'_',dir=output))
            result=Runner(cfg,method,2,folder).run()
            self.assertEqual(len(result['archive']),24)
            self.assertEqual(sum(r['parameter_evaluations'] for r in result['archive']),336)
            self.assertEqual(len(result['validation']),312)
            self.assertGreater(len(result['p_phi_history']),1)
            self.assertTrue(any(r['update']['updated'] for r in result['p_phi_history']))
            selected=select_candidate(result['validation'])
            self.assertEqual(selected['params'],result['frozen']['params'])
            for row in result['archive']:
                for point in row['logs']:
                    self.assertEqual(point['score'],point['Fe_H'])
            resumed=Runner(cfg,method,2,folder).run()
            self.assertEqual(result['evaluation_order'],resumed['evaluation_order'])
            self.assertEqual(result['frozen']['architecture'],resumed['frozen']['architecture'])
            self.assertEqual(result['frozen']['params'],resumed['frozen']['params'])
            self.assertEqual(resumed['ledger_this_invocation']['channel_evaluations'],0)


if __name__=='__main__':
    unittest.main()

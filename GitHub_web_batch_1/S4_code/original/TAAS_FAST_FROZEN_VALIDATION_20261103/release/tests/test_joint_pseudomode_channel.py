"""Physical/analytic regression and multi-time environment-memory tests."""
import copy
import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
import numpy as np
from nm_taas_s4.memory.pseudomode_channel import (
    PseudomodeChannelConfig, JointPseudomodeNoise, partial_trace_p)
from nm_taas_s4.lifetime.engine import LifetimeConfig
from nm_taas_s4.lifetime.objective import objective_values
from baseline_addons.fixed import FixedSBSEngine
from controlled_compare.model import CoordinatePolicy, CoordinateSBSEngine
from controlled_compare.physics import make_engine, PseudomodeCoordinateEngine
from controlled_compare.diagnostics import diagnose_environment, distance
from controlled_compare.run import validate,delta
from controlled_compare.search import Runner

ROOT=Path(__file__).resolve().parents[1]


def tiny(**kwargs):
    return PseudomodeChannelConfig(**dict({'N':6,'pseudomode_fock_dim':3,'half_rounds':4},**kwargs))


class FullHistory(PseudomodeCoordinateEngine):
    @staticmethod
    def memory_length(policy):
        return 4,False


class JointTests(unittest.TestCase):
    def test_single_excitation_analytic_damped_exchange(self):
        cfg=tiny(coupling_strength=.3,damping_rate=.2,number_dephasing_rate=0.)
        solver=JointPseudomodeNoise(cfg)
        ket=np.zeros(cfg.N*cfg.pseudomode_fock_dim,complex);ket[cfg.pseudomode_fock_dim]=1
        state=np.outer(ket,ket.conj())
        omega=np.sqrt(.3**2-.2**2/16)
        for t in (0,.1,1.,4.,6.,10.,20.):
            out=solver.evolve(state,t)
            cavity=partial_trace_p(out,cfg.N,cfg.pseudomode_fock_dim)
            u=np.exp(-.2*t/4)*(np.cos(omega*t)+.2*np.sin(omega*t)/(4*omega))
            self.assertAlmostEqual(cavity[1,1].real,u*u,places=12)
            self.assertAlmostEqual(np.trace(out).real,1.,places=12)

    def test_entangled_reference_trace_preservation_and_cp(self):
        cfg=tiny(N=4,pseudomode_fock_dim=2,thermal_occupation=.07,pseudomode_detuning=.2)
        solver=JointPseudomodeNoise(cfg);d=solver.dim
        bell=np.eye(d).reshape(-1)/np.sqrt(d)
        out=solver.evolve(np.outer(bell,bell),3.7)
        reduced=np.einsum('aibi->ab',out.reshape(d,d,d,d))
        np.testing.assert_allclose(reduced,np.eye(d)/d,atol=2e-12)
        self.assertGreater(np.linalg.eigvalsh((out+out.conj().T)/2)[0],-2e-12)

    def test_linear_unnormalized_and_nondensity_reference_blocks(self):
        cfg=tiny(N=4,pseudomode_fock_dim=2)
        solver=JointPseudomodeNoise(cfg);d=solver.dim
        rng=np.random.default_rng(19)
        a=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d))
        b=a.T*.23+np.eye(d)*.7
        np.testing.assert_allclose(solver.evolve(.3*a+.2j*b,.7),
            .3*solver.evolve(a,.7)+.2j*solver.evolve(b,.7),atol=2e-12)
        self.assertLess(abs(np.trace(solver.evolve(a,.7))-np.trace(a)),2e-12)

    def test_g_zero_returns_existing_markov_channel_with_nonzero_policy(self):
        cfg=tiny(coupling_strength=0.,loss_rate=.0006,thermal_occupation=.1)
        old=LifetimeConfig(N=cfg.N,half_rounds=cfg.half_rounds,
            loss_implementation='scipy_sparse',unitary_implementation='dense_reference',fuse_noise_segments=False)
        p=CoordinatePolicy((1,30,45,46),(.2,-.4,.3,.1))
        a=make_engine(cfg).evaluate(p);b=CoordinateSBSEngine(old).evaluate(p)
        self.assertLess(delta(a,b),2e-10)
        self.assertLess(delta(make_engine(cfg).evaluate(p,no_qec=True),
                              CoordinateSBSEngine(old).evaluate(p,no_qec=True)),2e-10)
        for row in a['branch_weights']:
            self.assertAlmostEqual(sum(row['controller_state_weights']),1.,places=11)

    def test_fixed_sbs_independent_controls_and_common_physics(self):
        cfg=tiny()
        zero=CoordinatePolicy((0,),(0.,))
        fixed=make_engine(cfg,fixed=True).evaluate()
        learned=make_engine(cfg).evaluate(zero)
        self.assertLess(delta(fixed,learned),2e-12)
        self.assertFalse(fixed['standard_sbs_definition']['uses_project_reward'])
        with self.assertRaises(TypeError):make_engine(cfg,fixed=True).evaluate(zero)

    def test_full_history_and_joint_aggregation_agree(self):
        cfg=tiny(coupling_strength=.1,damping_rate=.03)
        policy=CoordinatePolicy((2,30,31,60),(.2,.3,-.4,.5))
        a=make_engine(cfg).evaluate(policy)
        b=FullHistory(cfg).evaluate(policy)
        self.assertLess(delta(a,b),2e-10)
        self.assertEqual(a['resource']['max_controller_states_used'],8)
        self.assertEqual(b['resource']['max_controller_states_used'],16)

    def test_measurement_preserves_joint_memory(self):
        engine=make_engine(tiny(coupling_strength=.15,damping_rate=.02))
        state=engine.initial_choi()
        branches=engine.instrument(state,np.zeros(15),1)
        joint=sum(branches)
        self.assertAlmostEqual(sum(np.trace(x).real for x in branches),1.,places=11)
        refreshed=engine.reset_pseudomode(joint)
        self.assertGreater(np.linalg.norm(joint-refreshed),1e-4)
        np.testing.assert_allclose(partial_trace_p(joint,6,3),partial_trace_p(refreshed,6,3),atol=1e-12)

    def test_causal_break_witness_and_zero_coupling_negative_control(self):
        cfg=tiny(half_rounds=76)
        witness=diagnose_environment(cfg,samples=24)
        self.assertTrue(witness['physicality_passed'])
        self.assertTrue(witness['causal_break_memory_detected'])
        self.assertLess(witness['fine']['causal_break']['future_distance_if_bath_also_reset'],1e-12)
        off=diagnose_environment(replace(cfg,coupling_strength=0.),samples=24)
        self.assertFalse(off['nonmarkovian_memory_witness_passed'])
        refreshed=diagnose_environment(replace(cfg,bath_reset='each_half_round'),samples=24)
        self.assertFalse(refreshed['causal_break_memory_detected'])

    def test_strong_exchange_has_independent_backflow(self):
        report=diagnose_environment(tiny(half_rounds=6,coupling_strength=.3,damping_rate=.2,
                                         number_dephasing_rate=0.),samples=80)
        self.assertTrue(report['BLP_backflow_detected'])
        self.assertGreater(report['sampled_BLP_lower_bound'],.2)

    def test_expm_partition_convergence(self):
        cfg=tiny(coupling_strength=.05)
        p=CoordinatePolicy((2,31),(.1,.2))
        self.assertLess(delta(make_engine(cfg).evaluate(p),
            make_engine(replace(cfg,exact_noise_partitions=2)).evaluate(p)),2e-10)

    def test_explicit_config_rejects_fallback_and_bad_dimensions(self):
        for kwargs in ({'compute_backend':'torch_resident'},{'fuse_noise_segments':True},
                       {'pseudomode_fock_dim':1},{'noise_solver':'exact_cptp'},
                       {'damping_rate':0},{'bath_reset':'sometimes'}):
            with self.assertRaises(ValueError):tiny(**kwargs).validate()
        for filename in ('controlled_pseudomode_full24.json','controlled_pseudomode_reset_full24.json'):
            validate(json.loads((ROOT/'configs'/filename).read_text(encoding='utf-8')))


class SearchIntegrationTests(unittest.TestCase):
    def test_joint_full_budget_search_resume_and_physics_guard(self):
        cfg=json.loads((ROOT/'configs/controlled_pseudomode_full24.json').read_text(encoding='utf-8'))
        cfg['memory'].update(N=4,pseudomode_fock_dim=2,half_rounds=2)
        output=Path(os.environ['CONTROLLED_TEST_OUTPUT']);output.mkdir(parents=True,exist_ok=True)
        for method in ('taas_mf','taas'):
            folder=Path(tempfile.mkdtemp(prefix='joint_'+method+'_',dir=output))
            result=Runner(cfg,method,2,folder).run()
            self.assertEqual(len(result['archive']),24)
            self.assertEqual(sum(x['parameter_evaluations'] for x in result['archive']),336)
            self.assertEqual(len(result['validation']),312)
            self.assertTrue(all(x['score']==objective_values(x['summary'])['Fe_H'] for x in result['archive']))
            resumed=Runner(cfg,method,2,folder).run()
            self.assertEqual(result['evaluation_order'],resumed['evaluation_order'])
            self.assertEqual(result['frozen']['params'],resumed['frozen']['params'])
            self.assertEqual(resumed['ledger_this_invocation']['channel_evaluations'],0)
            changed=copy.deepcopy(cfg);changed['memory']['coupling_strength']*=2
            with self.assertRaises(ValueError):Runner(changed,method,2,folder)


if __name__=='__main__':
    unittest.main()

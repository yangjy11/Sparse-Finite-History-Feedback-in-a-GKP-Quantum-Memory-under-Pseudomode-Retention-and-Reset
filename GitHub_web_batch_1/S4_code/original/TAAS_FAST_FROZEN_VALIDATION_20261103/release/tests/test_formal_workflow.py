"""Contracts, checkpoint integrity, numerical comparisons, and scope guards."""
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from controlled_compare.run import bound,read
from formal_experiments.cli import smoke_config
from formal_experiments.workflow import (ROOT,formal_validate,audit_plan,contract_for,
                                         run_one,compare_results,check_frozen)
from nm_taas_s4.memory.pipeline import write_json,source_manifest,fingerprint


class FormalWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.cfg=read(ROOT/'configs/controlled_pseudomode_full24.json')
        parent=Path(os.environ['CONTROLLED_TEST_OUTPUT']).resolve();parent.mkdir(parents=True,exist_ok=True)
        self.folder=Path(tempfile.mkdtemp(prefix='formal_contract_',dir=parent)).resolve()
        self.assertTrue(self.folder.is_relative_to(parent))

    def test_formal_guards_do_not_allow_small_batch_settings(self):
        formal_validate(self.cfg)
        with self.assertRaises(ValueError):formal_validate(smoke_config(self.cfg))
        for key,value in (('episodes',1),('population',2)):
            cfg=copy.deepcopy(self.cfg);cfg['trainer'][key]=value
            with self.assertRaises(ValueError):formal_validate(cfg)

    def test_full_two_dimensional_and_partition_audit_plan(self):
        self.assertEqual(audit_plan(self.cfg),{'cavity':{'N':128},'bath':{'pseudomode_fock_dim':12},
            'corner':{'N':128,'pseudomode_fock_dim':12},'partition':{'exact_noise_partitions':2}})
        bad=copy.deepcopy(self.cfg);bad['test_memory']['N']=64
        with self.assertRaises(ValueError):audit_plan(bad)

    def test_atomic_json_preserves_checkpoint_when_serialization_fails(self):
        path=self.folder/'atomic.json';write_json(path,{'complete':True})
        with self.assertRaises(FloatingPointError):write_json(path,{'bad':float('nan')})
        self.assertEqual(read(path),{'complete':True})
        self.assertFalse(list(self.folder.glob('*.tmp')))

    def test_manifest_ignores_generated_output_python(self):
        old=source_manifest()
        path=ROOT/'validation'/'_source_manifest_output_probe.py'
        self.assertFalse(path.exists())
        try:
            path.write_text('GENERATED_OUTPUT = True\n',encoding='utf-8')
            self.assertEqual(old,source_manifest())
        finally:path.unlink(missing_ok=True)
        self.assertIn('run_formal.py',old)
        self.assertIn('formal_experiments/workflow.py',old)

    def test_changed_scientific_config_cannot_resume(self):
        cfg=smoke_config(self.cfg)
        bound(self.folder/'experiment_contract.json',contract_for(cfg,False))
        changed=copy.deepcopy(cfg);changed['memory']['coupling_strength']*=1.1
        with self.assertRaisesRegex(ValueError,'contract mismatch'):
            run_one(changed,self.folder,'report',formal=False)

    def test_frozen_barrier_rejects_tampering_and_partial_method_set(self):
        policies=[{'method':m,'outer_seed':s,'architecture':[0],'params':[0.]}
                  for s in (2,24,52) for m in ('taas','taas_mf')]
        write_json(self.folder/'all_frozen_before_test.json',policies)
        write_json(self.folder/'freeze_complete.json',{'frozen_sha256':fingerprint(policies)})
        self.assertEqual(check_frozen(self.folder),policies)
        policies[0]['params']=[.1];write_json(self.folder/'all_frozen_before_test.json',policies)
        with self.assertRaises(ValueError):check_frozen(self.folder)

    def test_comparison_checks_all_curve_readouts_and_leakage(self):
        # Deliberately artificial unit-test fixture, not experimental evidence.
        a={'summary':{'final_entanglement_fidelity':.8,'process_fidelity_time_area':.9},
           'rows':[{'time':0.,'entanglement_fidelity':1.,'true_leakage':0.},
                   {'time':1.,'entanglement_fidelity':.8,'true_leakage':.1}]}
        b=copy.deepcopy(a);b['rows'][0]['entanglement_fidelity']-=.02;b['rows'][1]['true_leakage']+=.03
        d=compare_results(a,b)
        self.assertAlmostEqual(d['max_Fe_curve_difference'],.02)
        self.assertAlmostEqual(d['max_leakage_curve_difference'],.03)
        b['rows'][1]['time']=2.
        with self.assertRaises(ValueError):compare_results(a,b)

    def test_paired_environment_export_requires_matched_scientific_settings(self):
        from formal_experiments.report import export_paired_scenarios
        cfg=smoke_config(self.cfg)
        # Artificial summary fixtures test bookkeeping, not effect sizes.
        a={'config':cfg,'scope':'pipeline_test_only','numerical_acceptance_passed':False,
           'paired':[{'outer_seed':s,'TAAS_minus_MF_Fe_H':.02} for s in (2,24,52)]}
        b=copy.deepcopy(a)
        for key in ('memory','test_memory'):b['config'][key]['bath_reset']='each_half_round'
        for row in b['paired']:row['TAAS_minus_MF_Fe_H']=.01
        write_json(self.folder/'retained/summary.json',a);write_json(self.folder/'reset/summary.json',b)
        export_paired_scenarios(self.folder)
        paired=read(self.folder/'paired_environment_summary.json')
        self.assertEqual(paired['scope'],'pipeline_test_only')
        self.assertAlmostEqual(paired['cases'][0]['difference_of_differences'],.01)
        b['config']['memory']['coupling_strength']*=1.1
        write_json(self.folder/'reset/summary.json',b)
        with self.assertRaises(ValueError):export_paired_scenarios(self.folder)


if __name__=='__main__':unittest.main()

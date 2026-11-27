"""Frozen-contract, resumable equal-budget controlled comparison."""
import argparse
import copy
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
from nm_taas_s4.memory.pipeline import write_json, fingerprint, source_manifest
from nm_taas_s4.lifetime.engine import LifetimeConfig
from nm_taas_s4.lifetime.objective import PROFILE, DEFINITION, objective_values
from nm_taas_s4.lifetime.calibration import pure_instrument_audit
from baseline_addons.engine import standard_config
from baseline_addons.fixed import FixedSBSEngine
from . import PROTOCOL
from .model import CoordinatePolicy, CoordinateSBSEngine, METHOD_MAX_ID
from .search import Runner
from .physics import physics_config, make_engine
from nm_taas_s4.memory.pseudomode_channel import PseudomodeChannelConfig


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def bound(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError('immutable run contract mismatch: '+str(path))
    else:
        write_json(path,data)


def validate(config):
    if config['protocol'] != PROTOCOL or config['objective_profile'] != PROFILE:
        raise ValueError('wrong controlled-comparison objective/protocol')
    if config['methods'] != ['taas','taas_mf'] or config['outer_seeds'] != [2,24,52]:
        raise ValueError('the declared two-method three-seed comparison is required')
    if config['selection_rule'] != 'fe_then_ae_exact' or config['selection_tolerance'] != 0:
        raise ValueError('strict Fe then Ae selection required')
    tr = config['trainer']
    if tr['population'] < 2 or tr['population'] % 2 or tr['episodes'] < 1:
        raise ValueError('positive rounds and even mirrored-ES population required')
    s = config['search']
    if s['unique_architecture_budget'] != 24 or not 0 < s['uniform_mixture_mass'] < 1:
        raise ValueError('24 structures and finite common exploration mass required')
    train, test = physics_config(config['memory']), physics_config(config['test_memory'])
    for physics in (train,test):
        physics.validate()
        if physics.compute_backend != 'numpy' or physics.branch_mode != 'controller_exact':
            raise ValueError('this controlled-comparison release validates the exact CPU backend')
        if asdict(standard_config(physics)) != asdict(physics):
            raise ValueError('both phases must use the same declared standard sBs base')
        if physics.half_rounds != 76:
            raise ValueError('fixed common 76-half-round horizon required')
    cutoff_changes = {'N':test.N}
    if isinstance(train,PseudomodeChannelConfig) and isinstance(test,PseudomodeChannelConfig):
        cutoff_changes['pseudomode_fock_dim'] = test.pseudomode_fock_dim
    if asdict(replace(train,**cutoff_changes)) != asdict(test):
        raise ValueError('only cutoff may differ between training and test')
    if config['max_action'] != .14 or config['feature_scale'] != .03:
        raise ValueError('predeclared shared scales required')


def delta(a,b):
    fields = ('entanglement_fidelity','average_fidelity_unconditional','true_leakage',
              'choi_trace','choi_min_eigenvalue')
    return max(abs(x[k]-y[k]) for x,y in zip(a['rows'],b['rows']) for k in fields)


def preflight(config, output, contract):
    folder = output/'preflight'
    path = folder/'completed.json'
    if path.exists():
        saved = read(path)
        if saved['contract_sha256'] != fingerprint(contract) or not saved['passed']:
            raise ValueError('preflight mismatch')
        return saved
    folder.mkdir(parents=True,exist_ok=True)
    parity, clean = [], []
    zero = CoordinatePolicy((0,),(0.,))
    for physics in (config['memory'],config['test_memory']):
        cfg = physics_config(physics)
        print(f'PREFLIGHT N={cfg.N}: fixed sBs and zero-feedback parity starting',flush=True)
        literal = make_engine(cfg,fixed=True).evaluate(store_choi=False)
        controlled = make_engine(cfg).evaluate(zero,store_choi=False)
        difference = delta(literal,controlled)
        assert difference <= 2e-10, 'zero feedback differs from fixed standard sBs'
        write_json(folder/f'standard_sbs_N{cfg.N}.json',literal)
        write_json(folder/f'controlled_zero_N{cfg.N}.json',controlled)
        parity.append({'N':cfg.N,'max_zero_vs_fixed_difference':difference,
                       **objective_values(literal['summary'])})
        if isinstance(cfg,PseudomodeChannelConfig):
            # This audit concerns only the unchanged ideal gates, not the bath.
            from dataclasses import fields
            clean_args = {f.name:getattr(cfg,f.name) for f in fields(LifetimeConfig)}
            clean_args.update(noise_model='none',noise_solver='exact_cptp',half_rounds=4)
            clean_config = LifetimeConfig(**clean_args)
        else:
            clean_config = replace(cfg,noise_model='none',half_rounds=4)
        audit = pure_instrument_audit(CoordinateSBSEngine(clean_config))
        write_json(folder/f'clean_instrument_N{cfg.N}.json',audit)
        assert audit['full_cycle_Kraus_completeness_error'] < 1e-10
        assert audit['max_gate_unitarity_error'] < 1e-10
        clean.append({'N':cfg.N,'minimum_clean_F6':min(r['average_fidelity_unconditional'] for r in audit['rows']),
            'Kraus_error':audit['full_cycle_Kraus_completeness_error'],
            'unitarity_error':audit['max_gate_unitarity_error']})
    environment_diagnostics = None
    if isinstance(physics_config(config['memory']),PseudomodeChannelConfig):
        from .diagnostics import diagnose_environment
        environment_diagnostics = diagnose_environment(physics_config(config['test_memory']))
        write_json(folder/'environment_memory.json',environment_diagnostics)
        if config['test_memory']['bath_reset']=='never' and not environment_diagnostics['nonmarkovian_memory_witness_passed']:
            raise ValueError('environment memory not certified by independent diagnostics; do not start search')
    report = {'contract_sha256':fingerprint(contract),'passed':True,'zero_parity':parity,
        'environment_diagnostics':environment_diagnostics,
        'clean_instrument':clean,'finished_before_training_unix':time.time(),
        'calibration_policy':'literal fixed standard sBs, no fitting or reuse of the other template certificate',
        'scope':'circuit identity and physicality; not full Fock convergence acceptance'}
    write_json(path,report)
    print('PREFLIGHT PASSED '+json.dumps(parity),flush=True)
    return report


def search_job(config, output_str, method, seed, contract_hash):
    folder = Path(output_str)/'search'/f'{method}_{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    identity = {'experiment':contract_hash,'method':method,'outer_seed':seed}
    bound(folder/'contract.json',identity)
    if (folder/'completed.json').exists():
        saved=read(folder/'completed.json')
        if saved['frozen_sha256'] != fingerprint(read(folder/'frozen.json')):
            raise ValueError('frozen artifact changed')
        return read(folder/'frozen.json')
    start = time.perf_counter()
    result = Runner(config,method,seed,folder).run()
    assert len(result['archive']) == 24
    expected = 2+config['trainer']['episodes']*config['trainer']['population']
    assert all(r['parameter_evaluations'] == expected for r in result['archive'])
    write_json(folder/'search.json',result)
    write_json(folder/'validation.json',result['validation'])
    write_json(folder/'frozen.json',result['frozen'])
    write_json(folder/'completed.json',{'completed':True,'structures':24,
        'training_requests':24*expected,'seconds_this_invocation':time.perf_counter()-start,
        'frozen_sha256':fingerprint(result['frozen'])})
    return result['frozen']


def test_job(config, output_str, frozen, contract_hash):
    output = Path(output_str)
    tag = f"{frozen['method']}_{frozen['outer_seed']}"
    path = output/'evaluation'/f'{tag}.json'
    identity = {'contract':contract_hash,'frozen':frozen,'test_memory':config['test_memory']}
    if path.exists():
        saved=read(path)
        assert saved['identity_sha256'] == fingerprint(identity)
        return saved
    start_unix = time.time()
    assert start_unix > read(output/'freeze_complete.json')['completed_unix']
    policy = CoordinatePolicy(tuple(frozen['architecture']),tuple(frozen['params']),
                              config['max_action'],config['feature_scale'])
    start = time.perf_counter()
    result = make_engine(config['test_memory']).evaluate(
        policy,seed=config['test_seed'],store_choi=False)
    saved = {'method':frozen['method'],'outer_seed':frozen['outer_seed'],'N':config['test_memory']['N'],
        'identity_sha256':fingerprint(identity),'result':result,'policy':policy.metadata(),
        'test_started_unix':start_unix,'test_seconds':time.perf_counter()-start,
        'objective_profile':PROFILE,'uses_project_reward':True,'formal_performance_evidence':False}
    write_json(path,saved)
    print('TEST '+tag+' '+json.dumps(objective_values(result['summary'])),flush=True)
    return saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--stage',choices=('preflight','search','test','all'),default='all')
    args = parser.parse_args()
    cfg = read(args.config); validate(cfg)
    output = Path(args.output).resolve(); output.mkdir(parents=True,exist_ok=True)
    sources = source_manifest()
    contract = {'config':cfg,'source_manifest':sources,'objective_definition':DEFINITION,
        'budget_unit':'unique sequence encodings; equal training evaluation requests, not equal wall time',
        'nested_policy_spaces':True,'only_method_difference':'permitted coordinate history features',
        'formal_convergence_acceptance':False}
    bound(output/'experiment_contract.json',contract)
    preflight(cfg,output,contract)
    if args.stage == 'preflight':
        return
    started = time.perf_counter()
    if args.stage in ('search','all'):
        frozen = []
        with ProcessPoolExecutor(max_workers=cfg['workers'],mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(search_job,cfg,str(output),m,s,fingerprint(contract))
                       for m in ('taas_mf','taas') for s in cfg['outer_seeds']]
            for future in as_completed(futures):
                frozen.append(future.result())
                write_json(output/'search_progress.json',frozen)
        frozen.sort(key=lambda p:(p['outer_seed'],p['method']))
        bound(output/'all_frozen_before_test.json',frozen)
        if not (output/'freeze_complete.json').exists():
            write_json(output/'freeze_complete.json',{'completed_unix':time.time(),
                'frozen_sha256':fingerprint(frozen),'search_wall_seconds_this_invocation':time.perf_counter()-started})
    if args.stage == 'search':
        return
    frozen = read(output/'all_frozen_before_test.json')
    assert len(frozen) == 6 and fingerprint(frozen) == read(output/'freeze_complete.json')['frozen_sha256']
    with ProcessPoolExecutor(max_workers=cfg['workers'],mp_context=multiprocessing.get_context('spawn')) as pool:
        results = list(pool.map(_test_tuple,[(cfg,str(output),p,fingerprint(contract)) for p in frozen]))
    standard = read(output/'preflight'/f"standard_sbs_N{cfg['test_memory']['N']}.json")
    write_json(output/'evaluation/standard_sbs.json',{'method':'standard_sbs','outer_seed':None,
        'N':cfg['test_memory']['N'],'result':standard,'uses_project_reward':False,
        'source':'this run preflight, fixed before training'})
    idle_path = output/'evaluation/no_qec_same_time.json'
    if not idle_path.exists():
        idle = make_engine(cfg['test_memory']).evaluate(
            CoordinatePolicy((0,),(0.,)),seed=cfg['test_seed'],no_qec=True)
        write_json(idle_path,{'method':'no_qec_same_time','outer_seed':None,'N':cfg['test_memory']['N'],
            'result':idle,'uses_project_reward':False})
    assert source_manifest() == sources
    write_json(output/'COMPLETED.json',{'completed':True,'completed_unix':time.time(),
        'method_seed_jobs':6,'structures_per_job':24,'total_structures':144,
        'training_requests':144*(2+cfg['trainer']['episodes']*cfg['trainer']['population']),
        'main_evaluation_cases':len(results)+2,'source_manifest_unchanged':True,
        'CUDA_executed':False,'formal_convergence_acceptance':False,
        'wall_seconds_this_invocation_excluding_preflight':time.perf_counter()-started})
    print('CONTROLLED FULL SEARCH COMPLETE',flush=True)


def _test_tuple(args):
    return test_job(*args)


if __name__ == '__main__':
    main()

"""Frozen, resumable formal comparison with independent numerical gates."""
import copy
import json
import multiprocessing
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import scipy
from controlled_compare.run import bound, read, validate, preflight, search_job, test_job
from controlled_compare.physics import make_engine, physics_config
from controlled_compare.model import CoordinatePolicy
from nm_taas_s4.memory.pipeline import write_json, fingerprint, source_manifest
from nm_taas_s4.lifetime.objective import DEFINITION, objective_values
from . import VERSION
from nm_taas_s4.memory.gpu_runtime import execution_contract, cuda_enabled

ROOT=Path(__file__).resolve().parents[1]
BASELINES=({'method':'standard_sbs','outer_seed':None,'architecture':[0],'params':[0.]},
           {'method':'no_qec_same_time','outer_seed':None,'architecture':[0],'params':[0.]})
STAGES=('preflight','search','test','audit','report')


def tag(policy):
    return policy['method'] if policy['outer_seed'] is None else f"{policy['method']}_{policy['outer_seed']}"


def audit_plan(cfg):
    rule=cfg['numerical_acceptance_for_reporting']
    nlo,nhi=rule['fock_cutoffs'];plo,phi=rule['pseudomode_cutoffs']
    if (nlo,plo)!=(cfg['test_memory']['N'],cfg['test_memory']['pseudomode_fock_dim']):
        raise ValueError('audit lower cutoffs must equal main test cutoffs')
    if nhi<=nlo or phi<=plo:raise ValueError('audit upper cutoffs must increase')
    return {'cavity':{'N':nhi},'bath':{'pseudomode_fock_dim':phi},
            'corner':{'N':nhi,'pseudomode_fock_dim':phi},
            'partition':{'exact_noise_partitions':2*cfg['test_memory']['exact_noise_partitions']}}


def formal_validate(cfg):
    validate(cfg)
    expected={'episodes':2,'population':6,'sigma':.2,'learning_rate':.1}
    if cfg['trainer']!=expected:raise ValueError('formal trainer is fixed at 2 rounds x 6 mirrored perturbations')
    for key in ('memory','test_memory'):
        if cfg[key]['noise_model']!='pseudomode_joint':raise ValueError('formal entry requires the joint pseudomode')
    audit_plan(cfg)


def contract_for(cfg,formal):
    return {'version':VERSION,'config':cfg,'source_manifest':source_manifest(),'execution':execution_contract(),
        'audit_plan':audit_plan(cfg),'objective_definition':DEFINITION,
        'scope':'formal_76_half_round_protocol' if formal else 'pipeline_test_only',
        'budget_unit':'unique ordered sequence encodings; equal evaluation budget, not equal wall time',
        'methods':['taas','taas_mf','standard_sbs','no_qec_same_time'],
        'audit_case_selection':'all six frozen learned policies and both fixed baselines at every planned audit setting',
        'worker_counts_are_execution_only':True,'no_automatic_acceptance_or_cutoff_relaxation':True}


def parallel(function,args,workers):
    if workers<1:raise ValueError('workers must be positive')
    if workers==1:return [function(*item) for item in args]
    results=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(function,*item) for item in args]
        for future in as_completed(futures):results.append(future.result())
    return results


def check_frozen(output):
    frozen=read(output/'all_frozen_before_test.json')
    barrier=read(output/'freeze_complete.json')
    if len(frozen)!=6 or fingerprint(frozen)!=barrier['frozen_sha256']:
        raise ValueError('all six frozen policies are required before evaluation')
    if {(p['method'],p['outer_seed']) for p in frozen}!={(m,s) for m in ('taas','taas_mf') for s in (2,24,52)}:
        raise ValueError('frozen method/seed set differs')
    return frozen


def evaluation_job(cfg,output_str,policy,memory,stage,contract_hash):
    output=Path(output_str);path=output/stage/(tag(policy)+'.json')
    identity={'contract':contract_hash,'policy':policy,'memory':memory,'stage':stage}
    expected=fingerprint(identity)
    if path.exists():
        saved=read(path)
        if saved['identity_sha256']!=expected:raise ValueError('evaluation checkpoint identity mismatch')
        return saved
    start_unix,start=time.time(),time.perf_counter()
    if start_unix<=read(output/'freeze_complete.json')['completed_unix']:raise ValueError('test before freeze')
    if policy['method']=='standard_sbs':
        # The fixed baseline was specified before training; its main test
        # propagation already exists in the preflight checkpoint.
        cached=output/'preflight'/f"standard_sbs_N{memory['N']}.json"
        if stage=='evaluation' and cached.exists():
            result=read(cached)
            if result['config']!=vars(physics_config(memory)):raise ValueError('fixed baseline physics mismatch')
        else:result=make_engine(memory,fixed=True).evaluate(store_choi=False)
    else:
        control=CoordinatePolicy(tuple(policy['architecture']),tuple(policy['params']),cfg['max_action'],cfg['feature_scale'])
        result=make_engine(memory).evaluate(control,seed=cfg['test_seed'],store_choi=False,
                                            no_qec=policy['method']=='no_qec_same_time')
    saved={'method':policy['method'],'outer_seed':policy['outer_seed'],'result':result,
        'identity_sha256':expected,'test_started_unix':start_unix,'test_seconds':time.perf_counter()-start,
        'uses_project_reward':policy['method'] in ('taas','taas_mf'),'policy':policy,
        'scope':'raw frozen-policy evaluation; acceptance is reported separately'}
    write_json(path,saved)
    print(stage+' '+tag(policy)+' '+json.dumps(objective_values(result['summary'])),flush=True)
    return saved


def compare_results(reference,higher):
    a,b=reference['rows'],higher['rows']
    if len(a)!=len(b) or any(x['time']!=y['time'] for x,y in zip(a,b)):
        raise ValueError('audit curves must use identical observation times')
    va,vb=objective_values(reference['summary']),objective_values(higher['summary'])
    return {'Fe_H_abs_difference':abs(va['Fe_H']-vb['Fe_H']),
        'Ae_H_abs_difference':abs(va['Ae_H']-vb['Ae_H']),
        'max_Fe_curve_difference':max(abs(x['entanglement_fidelity']-y['entanglement_fidelity']) for x,y in zip(a,b)),
        'max_leakage_curve_difference':max(abs(x['true_leakage']-y['true_leakage']) for x,y in zip(a,b))}


def diagnostics(result):
    rows=result['rows']
    return {'max_trace_error':max(r['joint_trace_error'] for r in rows),
        'max_hermiticity_error':max(r['joint_hermiticity_error'] for r in rows),
        'min_decoded_choi_eigenvalue':min(r['choi_min_eigenvalue'] for r in rows),
        'max_trace_preservation_error':max(r['trace_preservation_error_frobenius'] for r in rows),
        'max_cavity_top4':max(r['fock_top4_population_worst_logical_input'] for r in rows),
        'max_bath_top1':max(r['pseudomode_top1_population_worst_logical_input'] for r in rows),
        'all_joint_psd_checks_executed':all(r['joint_psd_eigendecomposition_performed'] for r in rows)}


def acceptance(cfg,output):
    cases=[*check_frozen(output),*BASELINES]
    rules=cfg['numerical_acceptance_for_reporting'];tol=cfg['test_memory']['physicality_tolerance']
    comparisons=[];physical=[]
    for policy in cases:
        name=tag(policy);main=read(output/'evaluation'/(name+'.json'))['result']
        variants={'main':main}
        for stage in audit_plan(cfg):
            high=read(output/'audit'/stage/(name+'.json'))['result'];variants[stage]=high
            differences=compare_results(main,high)
            threshold=rules['partition_absolute_tolerance'] if stage=='partition' else rules['process_metric_tolerance']
            comparisons.append({'case':name,'audit':stage,**differences,'tolerance':threshold,
                                'passed':max(differences.values())<=threshold})
        # Conservative declared tail gate: check every computed state set,
        # not only a favorable larger-cutoff result or the final readout.
        for stage,result in variants.items():
            d=diagnostics(result)
            physics_passed=max(d['max_trace_error'],d['max_hermiticity_error'],d['max_trace_preservation_error'],
                               max(0.,-d['min_decoded_choi_eigenvalue']))<=tol
            tail_passed=(d['max_cavity_top4']<=rules['top4_population_tolerance'] and
                         d['max_bath_top1']<=rules['pseudomode_top1_population_tolerance'])
            physical.append({'case':name,'setting':stage,**d,'physicality_passed':physics_passed,
                             'boundary_passed':tail_passed})
    report={'completed':True,'comparisons':comparisons,'physicality_and_tails':physical,
        'process_comparisons_passed':all(r['passed'] for r in comparisons),
        'physicality_passed':all(r['physicality_passed'] for r in physical),
        'boundary_passed':all(r['boundary_passed'] for r in physical),
        'meaning':'finite cutoff/partition and stated tail criteria; not a theorem of continuum convergence',
        'full_joint_psd_certificate':False}
    report['numerical_acceptance_passed']=all(report[k] for k in ('process_comparisons_passed','physicality_passed','boundary_passed'))
    write_json(output/'AUDIT.json',report)
    return report


def run_one(cfg,output,stage='all',workers=1,eval_workers=1,formal=True):
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    if formal:formal_validate(cfg)
    else:
        physics_config(cfg['memory']).validate();physics_config(cfg['test_memory']).validate();audit_plan(cfg)
    contract=contract_for(cfg,formal);bound(output/'experiment_contract.json',contract)
    bound(output/'config.json',cfg);identity=fingerprint(contract)
    phases=STAGES if stage=='all' else (stage,)
    started=time.perf_counter()
    runtime={'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,
             'platform':platform.platform(),'workers':workers,'eval_workers':eval_workers,'started_unix':time.time(),
             'CUDA_used':cuda_enabled(),'execution':execution_contract(),'stage':stage,'contract_sha256':identity}
    write_json(output/'runtime'/(str(time.time_ns())+'.json'),runtime)
    if any(p in phases for p in ('preflight','search','test')):
        preflight(cfg,output,contract)
    if 'search' in phases:
        frozen=parallel(search_job,[(cfg,str(output),m,s,identity) for m in cfg['methods'] for s in cfg['outer_seeds']],workers)
        frozen.sort(key=lambda p:(p['outer_seed'],p['method']))
        bound(output/'all_frozen_before_test.json',frozen)
        if not (output/'freeze_complete.json').exists():
            write_json(output/'freeze_complete.json',{'completed_unix':time.time(),
                'frozen_sha256':fingerprint(frozen),'seconds_this_invocation':time.perf_counter()-started})
        print('ALL SIX POLICIES FROZEN',flush=True)
    if 'test' in phases:
        frozen=check_frozen(output)
        parallel(test_job,[(cfg,str(output),p,identity) for p in frozen],eval_workers)
        parallel(evaluation_job,[(cfg,str(output),p,cfg['test_memory'],'evaluation',identity) for p in BASELINES],eval_workers)
        write_json(output/'MAIN_TEST_COMPLETED.json',{'completed':True,'cases':8,'contract_sha256':identity})
    if 'audit' in phases:
        cases=[*check_frozen(output),*BASELINES]
        if not (output/'MAIN_TEST_COMPLETED.json').exists():raise ValueError('complete the main test before audits')
        for name,changes in audit_plan(cfg).items():
            memory=dict(cfg['test_memory'],**changes)
            parallel(evaluation_job,[(cfg,str(output),p,memory,'audit/'+name,identity) for p in cases],eval_workers)
        acceptance(cfg,output)
    if 'report' in phases:
        from .report import export_report
        export_report(output)
    if source_manifest()!=contract['source_manifest']:raise ValueError('source changed during run')
    audit=read(output/'AUDIT.json') if (output/'AUDIT.json').exists() else None
    completed=all((output/name).exists() for name in ('freeze_complete.json','MAIN_TEST_COMPLETED.json','AUDIT.json','summary.json'))
    result={'workflow_completed':completed,'scope':contract['scope'],'completed_unix':time.time(),
        'numerical_acceptance_passed':bool(audit and audit['numerical_acceptance_passed']),
        'formal_experiment_executed':bool(formal and completed),'source_manifest_unchanged':True,
        'CUDA_used':cuda_enabled(),'wall_seconds_this_invocation':time.perf_counter()-started}
    if completed:write_json(output/'WORKFLOW_COMPLETED.json',result)
    return result

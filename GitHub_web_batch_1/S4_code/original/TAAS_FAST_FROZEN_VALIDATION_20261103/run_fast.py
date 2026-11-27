"""Staged frozen-policy validation. No search, retraining or performance-based selection."""
import argparse,copy,gc,json,time
from pathlib import Path
import supplement as old
from fast_engine import FastFixed,FastCoordinate
from controlled_compare.model import CoordinatePolicy
from controlled_compare.physics import physics_config
from formal_experiments.workflow import tag,compare_results
from nm_taas_s4.memory.pipeline import fingerprint,source_manifest
HERE=Path(__file__).resolve().parent
save,read=old.save,old.read

def history_zero(policy):
    p=copy.deepcopy(policy);p['method']='taas_history_zero'
    p['parent_frozen_sha256']=fingerprint(policy)
    p['params']=[0. if i>30 else v for i,v in zip(p['architecture'],p['params'])]
    p['intervention']='set lag2/lag3 coefficients to zero; retain all other frozen coefficients; no retraining'
    return p

def difference(a,b,tolerance):
    values=compare_results(a['result'],b['result'])
    return dict(differences=values,tolerance=tolerance,passed=max(values.values())<=tolerance)

def run_case(out,identity,env,record,policy,setting,samples,checkpoint_every):
    n,p,q=setting;name=tag(policy)
    folder=out/'cases'/env/name/f'N{n}_P{p}_Q{q}_S{samples}'
    memory=dict(record['config']['test_memory'],N=n,pseudomode_fock_dim=p,exact_noise_partitions=q)
    case_identity=fingerprint(dict(root=identity,env=env,policy=policy,memory=memory,samples=samples))
    contract=dict(identity=case_identity,policy=policy,memory=memory,samples=samples)
    if (folder/'contract.json').exists() and read(folder/'contract.json')!=contract:raise ValueError('case contract mismatch')
    save(folder/'contract.json',contract)
    if (folder/'COMPLETE.json').exists():
        report=read(folder/'COMPLETE.json')
        for file,sha in report['hashes'].items():
            if old.sha(folder/file)!=sha:raise ValueError('completed case artifact changed')
        if not report.get('all_passed',False):raise RuntimeError('cached case diagnostics failed; cannot accept or reuse as passed')
        return dict(report=report,result=read(folder/'evaluation.json'))
    if (folder/'REJECTED.json').exists():raise RuntimeError('previously rejected boundary setting: '+str(folder))
    imports=HERE/'validated_import'
    if name=='standard_sbs' and (imports/'manifest.json').exists():
        manifest=read(imports/'manifest.json');key=f'{env}/{name}/N{n}_P{p}_Q{q}_S{samples}'
        if manifest['input_sha256']!=old.EXPECTED_INPUT or manifest['original_source_manifest']!=source_manifest():raise ValueError('import source differs')
        if key in manifest['cases']:
            item=manifest['cases'][key];src=imports/key
            for file,sha in item['hashes'].items():
                if old.sha(src/file)!=sha:raise ValueError('import artifact checksum differs')
            result=read(src/'evaluation.json');snapshots=read(src/'snapshots.json')
            if result['config']!=vars(physics_config(memory)) or item['policy']!=policy:raise ValueError('import physical configuration or policy differs')
            report=old.gate_report(result,snapshots)
            if not report['all_passed']:raise ValueError('imported case fails current checks')
            save(folder/'evaluation.json',result);save(folder/'snapshots.json',snapshots)
            report['hashes']={file:old.sha(folder/file) for file in ('evaluation.json','snapshots.json')}
            report['import_provenance']=item
            save(folder/'COMPLETE.json',report)
            print('REUSED VERIFIED '+key,flush=True)
            return dict(report=report,result=result)
    start=time.perf_counter()
    def progress(step,total):
        peak=max(r['top4_worst'] for r in engine.snapshots)
        bath=max(r['bath_top1_worst'] for r in engine.snapshots)
        save(out/'PROGRESS.json',dict(environment=env,case=name,N=n,Np=p,partitions=q,samples=samples,
            half_round=step,total=total,top4_peak=peak,bath_peak=bath,seconds_this_invocation=time.perf_counter()-start,updated_unix=time.time()))
        print(f'{env} {name} N={n} P={p} Q={q} S={samples} {step}/{total} tail={peak:.4g}',flush=True)
        if peak>1e-6 or bath>1e-6:
            save(folder/'REJECTED.json',dict(reason='sampled boundary exceeds unchanged tolerance',step=step,top4=peak,bath=bath,accepted=False))
            raise RuntimeError('cutoff rejected; no automatic expansion or threshold relaxation')
    engine=(FastFixed if name=='standard_sbs' else FastCoordinate)(physics_config(memory),samples,
        folder/'checkpoint',case_identity,checkpoint_every,progress)
    try:
        if name=='standard_sbs':result=engine.evaluate()
        else:
            cfg=record['config'];control=CoordinatePolicy(tuple(policy['architecture']),tuple(policy['params']),cfg['max_action'],cfg['feature_scale'])
            result=engine.evaluate(control,seed=cfg['test_seed'],no_qec=name=='no_qec_same_time')
        report=old.gate_report(result,engine.snapshots)
        save(folder/'evaluation.json',result);save(folder/'snapshots.json',engine.snapshots)
        report['hashes']={file:old.sha(folder/file) for file in ('evaluation.json','snapshots.json')}
        report['seconds_this_invocation']=time.perf_counter()-start
        save(folder/'COMPLETE.json',report)
        if not report['all_passed']:raise RuntimeError('case diagnostics failed')
        return dict(report=report,result=result)
    finally:
        del engine;gc.collect()
        import torch
        torch.cuda.empty_cache()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,default=HERE/'audit_review.zip')
    ap.add_argument('--output',type=Path,default=HERE/'results_fast')
    ap.add_argument('--stage',choices=['preflight','main','audit','all'],default='all')
    ap.add_argument('--N',type=int,nargs=2,default=[320,384])
    ap.add_argument('--P',type=int,nargs=2,default=[4,8])
    ap.add_argument('--checkpoint-every',type=int,default=4)
    args=ap.parse_args();out=args.output.resolve()
    if not 4<=args.N[0]<args.N[1] or not 2<=args.P[0]<args.P[1] or args.checkpoint_every<1:raise ValueError('invalid cutoffs/checkpoint interval')
    data=old.checked_input(args.input)
    contract=dict(version='fast_frozen_v1',input_sha256=old.EXPECTED_INPUT,original_source=source_manifest(),
        extension={p.name:old.sha(p) for p in HERE.glob('*.py') if p.name in ('observed_engine.py','supplement.py','fast_engine.py','checkpoint.py','resume_loop.py','run_fast.py')},
        N=args.N,P=args.P,H=369.1,half_rounds=76,main_noise_samples=2,refinement=[4,8],
        boundary=1e-6,curve=1e-4,physicality=2e-10,partition=2e-10,sampling_peak=1e-8,
        scope='new explicit 4/8 pseudomode protocol; 22 cases including six fixed-coefficient history ablations; all five settings audited',
        acceptance='sampled diagnostics and finite cutoff comparisons, not a continuous-time or infinite-dimensional proof',
        automatic_cutoff_expansion=False,full_joint_psd_certificate=False)
    if (out/'contract.json').exists() and read(out/'contract.json')!=contract:raise ValueError('different run contract: use a new output directory')
    save(out/'contract.json',contract);identity=fingerprint(contract)
    n,nh=args.N;p,ph=args.P
    settings=dict(main=(n,p,1),bath=(n,ph,1),cavity=(nh,p,1),corner=(nh,ph,1),partition=(n,p,2))
    cases={env:record['policies']+[history_zero(x) for x in record['policies'] if x['method']=='taas'] for env,record in data.items()}
    for env in data:save(out/env/'policies.json',cases[env])
    def run(env,policy,label='main',samples=2):return run_case(out,identity,env,data[env],policy,settings[label],samples,args.checkpoint_every)
    def audit_case(env,policy,fixed=False):
        variants={label:run(env,policy,label) for label in settings}
        checks=[difference(variants['main'],variants[label],2e-10 if label=='partition' else 1e-4) for label in settings if label!='main']
        for label in (('main','corner') if fixed else ('main',)):
            previous=variants[label]
            for samples in (4,8):
                refined=run(env,policy,label,samples)
                delta=max(abs(refined['report'][k]-previous['report'][k]) for k in ('max_cavity_top4','max_bath_top1'))
                check=difference(previous,refined,2e-10)
                check.update(sampling_peak_change=delta)
                check['passed']=check['passed'] and delta<=1e-8
                # Fixed sBs always checks 4->8; other cases stop at a stable 2->4 grid.
                if not fixed and check['passed']:
                    checks.append(check);break
                if samples==8:checks.append(check)
                previous=refined
        result=dict(environment=env,case=tag(policy),checks=checks,passed=all(x['passed'] for x in checks))
        save(out/'audit'/env/(tag(policy)+'.json'),result)
        if not result['passed']:raise RuntimeError('convergence or sampling audit failed: '+env+' '+tag(policy))
        return result
    try:
        if args.stage in ('preflight','all'):
            for env in data:audit_case(env,next(x for x in cases[env] if x['method']=='standard_sbs'),True)
            save(out/'PREFLIGHT_PASSED.json',dict(identity=identity,passed=True))
        if args.stage=='preflight':return 0
        if not (out/'PREFLIGHT_PASSED.json').exists() or read(out/'PREFLIGHT_PASSED.json')['identity']!=identity:raise ValueError('complete matching preflight before main/audit')
        # Main metrics are available before expensive policy-specific audit jobs.
        metrics=[]
        for env in data:
            for policy in cases[env]:
                result=run(env,policy)['result'];s=result['summary']
                metrics.append(dict(environment=env,case=tag(policy),method=policy['method'],seed=policy['outer_seed'],Fe_H=s['final_entanglement_fidelity'],Ae_H=s['process_fidelity_time_area']))
        pairs=[]
        for env in data:
            for seed in (2,24,52):
                row={x['method']:x for x in metrics if x['environment']==env and x['seed']==seed}
                pairs.append(dict(environment=env,seed=seed,TAAS_minus_MF_Fe=row['taas']['Fe_H']-row['taas_mf']['Fe_H'],history_effect_Fe=row['taas']['Fe_H']-row['taas_history_zero']['Fe_H'],history_effect_Ae=row['taas']['Ae_H']-row['taas_history_zero']['Ae_H']))
        summary=dict(identity=identity,metrics=metrics,paired=pairs,numerical_acceptance_passed=False,interpretation='posthoc frozen-policy and history-zero intervention; no significance or superiority claim')
        save(out/'MAIN_RESULTS_PROVISIONAL.json',summary)
        if args.stage=='main':return 0
        audits=[]
        for env in data:
            for policy in cases[env]:audits.append(audit_case(env,policy,policy['method']=='standard_sbs'))
        summary.update(numerical_acceptance_passed=True,audits=audits)
        save(out/'FAST_VALIDATION_ACCEPTED.json',summary)
        return 0
    except Exception as exc:
        save(out/'STOPPED.json',dict(error=str(exc),type=type(exc).__name__,accepted=False,resume='repeat identical command after resolving runtime issue; numerical failures require a separately declared protocol'))
        raise

if __name__=='__main__':raise SystemExit(main())

"""Frozen-policy recovery after the reset seed-24 cavity boundary rejection."""
import argparse,copy,json,os,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent

def cavity_pair(env, policy):
    paired_methods = ('taas', 'taas_mf', 'taas_history_zero')
    if env == 'reset' and policy['outer_seed'] == 24 and policy['method'] in paired_methods:
        return 384, 448
    return 320, 384

def import_completed(r,source,source_root_contract,out,identity,env,record,policy,setting,samples):
    n,p,q=setting;name=r.tag(policy)
    relative=Path('cases')/env/name/f'N{n}_P{p}_Q{q}_S{samples}'
    src=source/relative;dst=out/relative
    if (dst/'COMPLETE.json').exists() or not (src/'COMPLETE.json').exists():return False
    memory=dict(record['config']['test_memory'],N=n,pseudomode_fock_dim=p,exact_noise_partitions=q)
    def case_contract(root):
        return dict(identity=r.fingerprint(dict(root=root,env=env,policy=policy,memory=memory,samples=samples)),policy=policy,memory=memory,samples=samples)
    if r.read(src/'contract.json')!=case_contract(r.fingerprint(source_root_contract)):
        raise ValueError('source case contract differs: '+str(src))
    old_report=r.read(src/'COMPLETE.json')
    if not old_report.get('all_passed'):raise ValueError('refusing failed source case')
    for file in ('evaluation.json','snapshots.json'):
        if r.old.sha(src/file)!=old_report['hashes'][file]:raise ValueError('source artifact hash differs: '+str(src/file))
    result=r.read(src/'evaluation.json');rows=r.read(src/'snapshots.json')
    if result['config']!=vars(r.physics_config(memory)):raise ValueError('source physical config differs')
    report=r.old.gate_report(result,rows)
    if not report['all_passed']:raise ValueError('import fails recomputed diagnostics')
    target_contract=case_contract(identity)
    if (dst/'contract.json').exists() and r.read(dst/'contract.json')!=target_contract:
        raise ValueError('target case contract differs')
    r.save(dst/'contract.json',target_contract)
    r.save(dst/'evaluation.json',result);r.save(dst/'snapshots.json',rows)
    report['hashes']={file:r.old.sha(dst/file) for file in ('evaluation.json','snapshots.json')}
    report['import_provenance']=dict(source=str(src.resolve()),root_fingerprint=r.fingerprint(source_root_contract),
        complete_sha256=r.old.sha(src/'COMPLETE.json'),artifact_hashes=old_report['hashes'])
    r.save(dst/'COMPLETE.json',report)
    print('REUSED VERIFIED '+str(relative),flush=True)
    return True

def execute(r,project,stage,interval):
    data=r.old.checked_input(project/'audit_review.zip')
    expected=r.read(HERE/'expected_sources.json')
    current={name:r.old.sha(project/name) for name in expected['original']['extension']}
    if current!=expected['original']['extension'] or r.source_manifest()!=expected['original']['original_source']:
        raise ValueError('experiment engine differs from verified release')
    sources={'original':project/'results_fast','probe':project/'results_noqec_bath_probe'}
    for name,folder in sources.items():
        if r.read(folder/'contract.json')!=expected[name]:raise ValueError(name+' source protocol differs')
    # Recheck the underlying case data below; a summary flag alone is never accepted.
    prior=project/'results_fast_recovered'
    contract=dict(version='fast_recovered_v1',input_sha256=r.old.EXPECTED_INPUT,source_contracts=expected,
        recovery_sha256='0c7ea9ce2dfcc55a7ed991d314c1f5b1447ea50f4e7513a4a005d09be48d0b07',N=[320,384],QEC_P=[4,8],no_QEC_P=[8,12],
        H=369.1,half_rounds=76,boundary=1e-6,curve=1e-4,physicality=2e-10,partition=2e-10,
        sampling_peak=1e-8,main_samples=2,refinement=[4,8],
        scope='Posthoc method-specific converged numerical bath cutoffs; original physical model and frozen policies unchanged',
        acceptance='All 22 cases, five settings each, sampling refinement; not continuous-time/infinite-dimensional proof')
    prior_contract=contract
    if r.read(prior/'contract.json')!=prior_contract:
        raise ValueError('previous recovery contract differs')
    out=project/'results_cavity_recovered'
    contract=dict(prior_contract, version='cavity_recovery_v2', recovery_sha256=r.old.sha(Path(__file__)),
        prior_identity=r.fingerprint(prior_contract),
        N=dict(default=[320,384],reset_seed24_taas_mf_and_history_zero=[384,448]),
        rationale='reset TAAS seed 24 cavity tail exceeded 1e-6 at half-cycle 48; common higher dimensions for its three paired controllers')
    if (out/'contract.json').exists() and r.read(out/'contract.json')!=contract:raise ValueError('recovery contract differs')
    r.save(out/'contract.json',contract);identity=r.fingerprint(contract)
    cases={env:record['policies']+[r.history_zero(p) for p in record['policies'] if p['method']=='taas'] for env,record in data.items()}
    def setting(env,policy,label):
        p,ph=(8,12) if policy['method']=='no_qec_same_time' else (4,8)
        n,nh=cavity_pair(env,policy)
        return dict(main=(n,p,1),bath=(n,ph,1),cavity=(nh,p,1),corner=(nh,ph,1),partition=(n,p,2))[label]
    def run(env,policy,label='main',samples=2):
        dims=setting(env,policy,label)
        import_completed(r,prior,prior_contract,out,identity,env,data[env],policy,dims,samples)
        source_name='probe' if policy['method']=='no_qec_same_time' else 'original'
        import_completed(r,sources[source_name],expected[source_name],out,identity,env,data[env],policy,dims,samples)
        result=r.run_case(out,identity,env,data[env],policy,dims,samples,interval)
        if not result['report']['all_passed']:raise RuntimeError('case diagnostics failed')
        return result
    def audit(env,policy):
        labels=('main','bath','cavity','corner','partition')
        variants={label:run(env,policy,label) for label in labels}
        checks=[dict(setting=label,**r.difference(variants['main'],variants[label],2e-10 if label=='partition' else 1e-4)) for label in labels[1:]]
        fixed=policy['method']=='standard_sbs'
        for label in (('main','corner') if fixed else ('main',)):
            previous=variants[label]
            for samples in (4,8):
                refined=run(env,policy,label,samples)
                check=r.difference(previous,refined,2e-10)
                delta=max(abs(refined['report'][k]-previous['report'][k]) for k in ('max_cavity_top4','max_bath_top1'))
                check.update(setting=label,samples=samples,sampling_peak_change=delta)
                check['passed']=check['passed'] and delta<=1e-8
                if not fixed and check['passed']:checks.append(check);break
                if samples==8:checks.append(check)
                previous=refined
        report=dict(environment=env,case=r.tag(policy),settings={label:setting(env,policy,label) for label in labels},checks=checks,passed=all(c['passed'] for c in checks))
        r.save(out/'audit'/env/(r.tag(policy)+'.json'),report)
        if not report['passed']:raise RuntimeError('numerical audit failed: '+env+' '+r.tag(policy))
        return report
    try:
        for env,policies in cases.items():r.save(out/env/'policies.json',policies)
        # Check the entire horizon and the higher cavity reference for the failed policy first.
        failed_policy=next(p for p in cases['reset'] if p['method']=='taas' and p['outer_seed']==24)
        first=run('reset',failed_policy,'main')
        reference=run('reset',failed_policy,'cavity')
        early=r.difference(first,reference,1e-4)
        r.save(out/'RESET_TAAS24_CAVITY_CHECK.json',early)
        if not early['passed']:raise RuntimeError('reset TAAS seed 24 cavity convergence failed at 384/448')
        # Both baselines now receive complete early audits. Already-completed sBs is reused.
        for env,policies in cases.items():
            for method in ('no_qec_same_time','standard_sbs'):
                audit(env,next(p for p in policies if p['method']==method))
        r.save(out/'PREFLIGHT_PASSED.json',dict(identity=identity,passed=True))
        if stage=='preflight':return 0
        metrics=[]
        for env,policies in cases.items():
            for policy in policies:
                result=run(env,policy)['result'];s=result['summary']
                metrics.append(dict(environment=env,case=r.tag(policy),method=policy['method'],seed=policy['outer_seed'],
                    N=setting(env,policy,'main')[0],Np=setting(env,policy,'main')[1],Fe_H=s['final_entanglement_fidelity'],Ae_H=s['process_fidelity_time_area']))
        pairs=[]
        for env in cases:
            for seed in (2,24,52):
                v={x['method']:x for x in metrics if x['environment']==env and x['seed']==seed}
                pairs.append(dict(environment=env,seed=seed,TAAS_minus_MF_Fe=v['taas']['Fe_H']-v['taas_mf']['Fe_H'],
                    history_effect_Fe=v['taas']['Fe_H']-v['taas_history_zero']['Fe_H'],history_effect_Ae=v['taas']['Ae_H']-v['taas_history_zero']['Ae_H']))
        summary=dict(identity=identity,metrics=metrics,paired=pairs,numerical_acceptance_passed=False,
            interpretation='Method-specific numerical cutoffs are disclosed; no retraining, significance or superiority claim')
        r.save(out/'MAIN_RESULTS_PROVISIONAL.json',summary)
        if stage=='main':return 0
        audits=[audit(env,p) for env,policies in cases.items() for p in policies]
        summary.update(numerical_acceptance_passed=True,audits=audits)
        r.save(out/'FAST_VALIDATION_ACCEPTED.json',summary)
        return 0
    except Exception as exc:
        r.save(out/'STOPPED.json',dict(error=str(exc),type=type(exc).__name__,accepted=False))
        raise

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project',type=Path,required=True)
    ap.add_argument('--stage',choices=['preflight','main','audit','all'],default='all')
    ap.add_argument('--checkpoint-every',type=int,default=4)
    args=ap.parse_args();project=args.project.resolve()
    if args.checkpoint_every<1:raise ValueError('checkpoint interval must be positive')
    os.environ['TAAS_RELEASE_ROOT']=str(project/'release');os.environ['TAAS_JOINT_BACKEND']='cuda'
    os.environ.setdefault('TAAS_GPU_RHS_BATCH','1')
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    sys.path.insert(0,str(project))
    import run_fast as r
    return execute(r,project,args.stage,args.checkpoint_every)

if __name__=='__main__':raise SystemExit(main())

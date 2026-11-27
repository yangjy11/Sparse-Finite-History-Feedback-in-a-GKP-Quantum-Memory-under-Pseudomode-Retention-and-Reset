"""Resume-only frozen-policy cutoff supplement. Never imports or runs a trainer/search."""
import argparse,gc,hashlib,json,os,time,zipfile
from pathlib import Path
import observed_engine as m
import numpy as np
from controlled_compare.model import CoordinatePolicy
from controlled_compare.physics import physics_config
from formal_experiments.workflow import BASELINES,tag,compare_results,diagnostics
from nm_taas_s4.memory.pipeline import fingerprint,source_manifest

EXPECTED_INPUT='7d9a67473ab5414c80a43607c673f2c5bb132b26cf33d2aaa4184edfaa5a63a1'
HERE=Path(__file__).resolve().parent

def save(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class BoundaryExceeded(RuntimeError):pass

def checked_input(path):
    if sha(path)!=EXPECTED_INPUT:raise ValueError('input archive SHA256 differs from audited frozen experiment')
    data={}
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:raise ValueError('input archive CRC failure')
        for env in ('retained','reset'):
            get=lambda p:json.loads(z.read(env+'/'+p))
            cfg=get('config.json');frozen=get('all_frozen_before_test.json');barrier=get('freeze_complete.json')
            if fingerprint(frozen)!=barrier['frozen_sha256']:raise ValueError('frozen policy hash differs')
            if get('experiment_contract.json')['source_manifest']!=source_manifest():raise ValueError('original engine source differs')
            if {(p['method'],p['outer_seed']) for p in frozen}!={(a,b) for a in ('taas','taas_mf') for b in (2,24,52)}:
                raise ValueError('must preserve all six learned policies')
            cases=[*frozen,*BASELINES]
            original={tag(p):get('evaluation/'+tag(p)+'.json')['result'] for p in cases}
            data[env]={'config':cfg,'policies':cases,'barrier':barrier,'original':original}
    return data

def gate_report(result,rows):
    d=diagnostics(result) if result is not None else {}
    boundary=max(r['top4_worst'] for r in rows)
    bath=max(r['bath_top1_worst'] for r in rows)
    snapshot_physical=max(max(r['trace_error'],r['trace_preservation_error'],max(0.,-r['minimum_photon_probability'])) for r in rows)
    physical=(result is not None and max(d['max_trace_error'],d['max_hermiticity_error'],
        d['max_trace_preservation_error'],max(0.,-d['min_decoded_choi_eigenvalue']),snapshot_physical)<=2e-10)
    return {'completed_full_horizon':result is not None,'max_cavity_top4':boundary,
        'max_bath_top1':bath,'snapshot_physicality_error':snapshot_physical,
        'peak_cavity':max(rows,key=lambda r:r['top4_worst']),
        'boundary_passed':boundary<=1e-6 and bath<=1e-6,'physicality_passed':physical,
        'original_readout_diagnostics':d,'all_passed':result is not None and boundary<=1e-6 and bath<=1e-6 and physical}

def run_case(out,env,record,policy,n,p,partitions,samples,identity,screen=True):
    cfg=record['config'];memory=dict(cfg['test_memory'],N=n,pseudomode_fock_dim=p,exact_noise_partitions=partitions)
    case=tag(policy);folder=out/'cases'/env/case/f'N{n}_P{p}_Q{partitions}_S{samples}'
    contract={'identity':identity,'environment':env,'policy':policy,'memory':memory,'samples':samples,
              'early_boundary_rejection':screen,'scope':'posthoc frozen-policy numerical supplement'}
    if (folder/'contract.json').exists() and read(folder/'contract.json')!=contract:raise ValueError('checkpoint contract mismatch: '+str(folder))
    save(folder/'contract.json',contract)
    if (folder/'COMPLETED.json').exists():
        saved=read(folder/'COMPLETED.json')
        for name,digest in saved['artifact_hashes'].items():
            if sha(folder/name)!=digest:raise ValueError('checkpoint artifact changed: '+str(folder/name))
        print('CACHED '+str(folder),flush=True)
        return {'folder':str(folder.relative_to(out)),**saved,'result':read(folder/'evaluation.json') if saved['completed_full_horizon'] else None}
    print('START '+str(folder),flush=True);start=time.perf_counter();result=None;reason=None
    def progress(step,total):
        rows,_,_=engine.diagnostic_data()
        peak=max(x['top4_worst'] for x in rows);bath=max(x['bath_top1_worst'] for x in rows)
        save(out/'PROGRESS.json',{'environment':env,'case':case,'N':n,'Np':p,'partitions':partitions,'samples':samples,
            'half_round':step,'total_half_rounds':total,'peak_top4_so_far':peak,'peak_bath_top1_so_far':bath,
            'seconds_this_case':time.perf_counter()-start,'updated_unix':time.time()})
        if step%8==0:print(f'PROGRESS {env} {case} N={n} P={p} {step}/{total} tail={peak:.8g}',flush=True)
        if screen and (peak>1e-6 or bath>1e-6):raise BoundaryExceeded('already violates unchanged boundary threshold; partial horizon cannot qualify')
    engine=(m.ObservedFixed if case=='standard_sbs' else m.ObservedCoordinate)(physics_config(memory),samples,progress)
    try:
        if case=='standard_sbs':result=engine.evaluate()
        else:
            control=CoordinatePolicy(tuple(policy['architecture']),tuple(policy['params']),cfg['max_action'],cfg['feature_scale'])
            result=engine.evaluate(control,seed=cfg['test_seed'],no_qec=case=='no_qec_same_time')
    except BoundaryExceeded as exc:reason=str(exc)
    rows,c,b=engine.diagnostic_data()
    save(folder/'snapshots.json',rows)
    np.savez_compressed(folder/'high_energy_distributions.npz',cavity_effects=c,bath_effects=b)
    save(folder/('evaluation.json' if result is not None else 'partial_rows.json'),result if result is not None else engine.rows_seen)
    report=gate_report(result,rows)
    report.update(reason=reason,seconds=time.perf_counter()-start,
        artifact_hashes={name:sha(folder/name) for name in ['snapshots.json','high_energy_distributions.npz','evaluation.json' if result is not None else 'partial_rows.json']})
    save(folder/'COMPLETED.json',report)
    print('DONE '+json.dumps({k:report[k] for k in ('completed_full_horizon','max_cavity_top4','max_bath_top1','all_passed','seconds')}),flush=True)
    del engine,c,b;gc.collect()
    import torch
    torch.cuda.empty_cache()
    return {'folder':str(folder.relative_to(out)),**report,'result':result}

def compact(x):return {k:v for k,v in x.items() if k!='result'}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,default=HERE/'audit_review.zip')
    ap.add_argument('--output',type=Path,default=HERE/'supplement_results')
    ap.add_argument('--ladder',type=int,nargs='+',default=[256,320,384,512,640,768,1024])
    ap.add_argument('--samples',type=int,default=4)
    args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if len(args.ladder)<2 or any(a>=b for a,b in zip(args.ladder,args.ladder[1:])):raise ValueError('strictly increasing ladder with at least two dimensions required')
    if args.samples<4:raise ValueError('at least four noise intervals per segment required for this supplement')
    data=checked_input(args.input)
    contract={'input_sha256':EXPECTED_INPUT,'original_source_manifest':source_manifest(),
        'extension_source_sha256':{name:sha(HERE/name) for name in ('observed_engine.py','supplement.py')},
        'cavity_ladder':args.ladder,'pseudomode_cutoffs':[8,12],'half_rounds':76,'samples':args.samples,
        'refinement_samples':2*args.samples,'boundary_tolerance':1e-6,'physicality_tolerance':2e-10,
        'curve_tolerance':1e-4,'partition_tolerance':2e-10,'sampling_peak_change_tolerance':1e-8,
        'policy_selection':'none; exact archived architectures/parameters and both fixed baselines',
        'acceptance':'every case at one common adjacent pair; all five settings must pass; sample convergence is not a continuous-time proof',
        'full_joint_psd_certificate':False,'preserve_original_failed_audit':True}
    if (out/'contract.json').exists() and read(out/'contract.json')!=contract:raise ValueError('supplement contract differs; use separate output')
    save(out/'contract.json',contract);identity=fingerprint(contract)
    for env,record in data.items():save(out/env/'frozen_source.json',record['policies'])
    fixed=next(x for x in BASELINES if x['method']=='standard_sbs')
    all_attempts=[]
    try:
        for lo,hi in zip(args.ladder,args.ladder[1:]):
            settings={'main':(lo,8,1),'cavity':(hi,8,1),'bath':(lo,12,1),'corner':(hi,12,1),'partition':(lo,8,2)}
            attempt={'N_low':lo,'N_high':hi,'fixed_sbs_passed':False,'all_frozen_passed':False,'checks':[]}
            cache={};failed=False
            # Fixed sBs is a prerequisite, so do not launch learned-policy jobs on a rejected cutoff.
            for env,record in data.items():
                variants={}
                for label,(n,p,q) in settings.items():
                    r=run_case(out,env,record,fixed,n,p,q,args.samples,identity)
                    cache[(env,'standard_sbs',label)]=r;variants[label]=r
                    attempt['checks'].append({'environment':env,'case':'standard_sbs','setting':label,**compact(r)})
                    if not r['all_passed']:failed=True;break
                if failed:break
                for label in ('cavity','bath','corner','partition'):
                    diff=compare_results(variants['main']['result'],variants[label]['result'])
                    tol=2e-10 if label=='partition' else 1e-4
                    check={'environment':env,'case':'standard_sbs','comparison':label,**diff,'passed':max(diff.values())<=tol}
                    attempt['checks'].append(check)
                    if not check['passed']:failed=True
                for label in ('main','corner'):
                    n,p,q=settings[label]
                    refined=run_case(out,env,record,fixed,n,p,q,2*args.samples,identity)
                    coarse=variants[label]
                    delta=max(abs(refined[k]-coarse[k]) for k in ('max_cavity_top4','max_bath_top1'))
                    ok=refined['all_passed'] and delta<=1e-8
                    attempt['checks'].append({'environment':env,'sampling_refinement':label,'peak_change':delta,'passed':ok,**compact(refined)})
                    if not ok:failed=True
                if failed:break
            attempt['fixed_sbs_passed']=not failed
            if not failed:
                for env,record in data.items():
                    for policy in record['policies']:
                        if tag(policy)=='standard_sbs':continue
                        variants={}
                        for label,(n,p,q) in settings.items():
                            r=run_case(out,env,record,policy,n,p,q,args.samples,identity)
                            cache[(env,tag(policy),label)]=r;variants[label]=r
                            attempt['checks'].append({'environment':env,'case':tag(policy),'setting':label,**compact(r)})
                            if not r['all_passed']:failed=True;break
                        if failed:break
                        for label in ('cavity','bath','corner','partition'):
                            diff=compare_results(variants['main']['result'],variants[label]['result'])
                            tol=2e-10 if label=='partition' else 1e-4
                            ok=max(diff.values())<=tol
                            attempt['checks'].append({'environment':env,'case':tag(policy),'comparison':label,**diff,'passed':ok})
                            if not ok:failed=True
                        if failed:break
                    if failed:break
            attempt['all_frozen_passed']=not failed;all_attempts.append(attempt)
            save(out/f'PAIR_N{lo}_N{hi}.json',attempt)
            if not failed:
                final={'completed':True,'numerical_acceptance_passed':True,'N':lo,'N_audit':hi,'Np':8,'Np_audit':12,
                       'original_audit_unchanged':True,'frozen_policies_unchanged':True,'scope':contract['acceptance'],
                       'contract_sha256':identity,'full_joint_psd_certificate':False,'methods':{},'paired_seed_differences':[]}
                for env,record in data.items():
                    final['methods'][env]=[]
                    for method in ('taas','taas_mf','standard_sbs','no_qec_same_time'):
                        names=[tag(p) for p in record['policies'] if p['method']==method]
                        results=[cache[(env,name,'main')]['result'] for name in names]
                        final['methods'][env].append({'method':method,'cases':names,
                            'Fe_H_mean':float(np.mean([r['summary']['final_entanglement_fidelity'] for r in results])),
                            'Ae_H_mean':float(np.mean([r['summary']['process_fidelity_time_area'] for r in results])),
                            'original_comparisons':{name:compare_results(record['original'][name],cache[(env,name,'main')]['result']) for name in names}})
                    for seed in (2,24,52):
                        a=cache[(env,f'taas_{seed}','main')]['result']['summary'];b=cache[(env,f'taas_mf_{seed}','main')]['result']['summary']
                        final['paired_seed_differences'].append({'environment':env,'seed':seed,'TAAS_minus_MF_Fe':a['final_entanglement_fidelity']-b['final_entanglement_fidelity'],'TAAS_minus_MF_Ae':a['process_fidelity_time_area']-b['process_fidelity_time_area']})
                save(out/'SUPPLEMENT_COMPLETED.json',final);print('SUPPLEMENT_ACCEPTED',flush=True);return 0
        save(out/'NOT_CONVERGED.json',{'completed_scan':True,'numerical_acceptance_passed':False,'attempts':all_attempts,
            'reason':'no common cutoff pair passed; extend ladder in a separately versioned contract, never relax criteria'})
        return 2
    except Exception as exc:
        save(out/'INTERRUPTED.json',{'numerical_acceptance_passed':False,'error_type':type(exc).__name__,'error':str(exc),
            'resume':'fix the resource/runtime issue and repeat the same command; complete cases are hash verified and reused'})
        raise

if __name__=='__main__':raise SystemExit(main())

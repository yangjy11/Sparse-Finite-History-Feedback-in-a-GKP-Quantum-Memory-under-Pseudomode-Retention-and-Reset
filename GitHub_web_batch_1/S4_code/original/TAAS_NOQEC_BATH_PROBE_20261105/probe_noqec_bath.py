"""Separate frozen no-QEC bath-cutoff probe; never changes the original run."""
import argparse,json,os,sys
from pathlib import Path

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project',type=Path,required=True)
    args=ap.parse_args();project=args.project.resolve()
    os.environ['TAAS_RELEASE_ROOT']=str(project/'release')
    os.environ['TAAS_JOINT_BACKEND']='cuda'
    os.environ.setdefault('TAAS_GPU_RHS_BATCH','1')
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key]='1'
    sys.path.insert(0,str(project))
    import run_fast as r
    data=r.old.checked_input(project/'audit_review.zip')
    out=project/'results_noqec_bath_probe'
    contract=dict(version='noqec_bath_probe_v1',input_sha256=r.old.EXPECTED_INPUT,
        original_source=r.source_manifest(),
        extension={name:r.old.sha(project/name) for name in ('run_fast.py','supplement.py','observed_engine.py','fast_engine.py','checkpoint.py','resume_loop.py')},
        probe_sha256=r.old.sha(Path(__file__)),N=320,P=[8,12],samples=2,partitions=1,
        half_rounds=76,H=369.1,boundary=1e-6,curve_tolerance=1e-4,
        scope='Independent no-QEC bath comparison only; not full numerical acceptance')
    if (out/'contract.json').exists() and r.read(out/'contract.json')!=contract:
        raise ValueError('probe contract differs; preserve old output and use its matching script')
    r.save(out/'contract.json',contract);identity=r.fingerprint(contract)
    comparisons=[]
    try:
        for env,record in data.items():
            policy=next(p for p in record['policies'] if p['method']=='no_qec_same_time')
            runs=[]
            for p in (8,12):
                print(f'START {env} no_qec N=320 P={p}',flush=True)
                case=r.run_case(out,identity,env,record,policy,(320,p,1),2,4)
                s=case['result']['summary']
                print(json.dumps(dict(environment=env,P=p,passed=case['report']['all_passed'],
                    Fe_H=s['final_entanglement_fidelity'],Ae_H=s['process_fidelity_time_area'],
                    bath_peak=case['report']['max_bath_top1'])),flush=True)
                runs.append(case)
            comparison=r.difference(runs[0],runs[1],1e-4)
            comparisons.append(dict(environment=env,**comparison))
            r.save(out/(env+'_comparison.json'),comparisons[-1])
            if not comparison['passed']:raise RuntimeError(env+' P8/P12 process-curve comparison failed')
        report=dict(bath_probe_passed=True,full_numerical_acceptance=False,comparisons=comparisons,
            remaining='Cavity, partition and sampling convergence for no-QEC; remaining frozen policies and audits')
        r.save(out/'BATH_PROBE_PASSED.json',report)
        print(json.dumps(report),flush=True)
    except Exception as exc:
        r.save(out/'STOPPED.json',dict(error=str(exc),type=type(exc).__name__,accepted=False))
        raise

if __name__=='__main__':main()

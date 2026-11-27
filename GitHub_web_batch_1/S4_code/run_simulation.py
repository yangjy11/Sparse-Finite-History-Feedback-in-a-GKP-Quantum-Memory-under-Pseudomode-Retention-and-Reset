"""Run one archived frozen policy or repeat the Appendix A-C computations."""
import argparse
import hashlib
import math
import os
from pathlib import Path
import sys

from rebuild import RESULTS, ROOT, read, require, tni

ORIGINAL = Path(__file__).resolve().parent / 'original'
RUN = ORIGINAL / 'TAAS_FAST_FROZEN_VALIDATION_20261103'
RELEASE = RUN / 'release'
STREAM = ORIGINAL / 'TAAS_VRAM_RECOVERY_20261107'


def verify_engine(config_dir):
    from nm_taas_s4.memory.pipeline import source_manifest
    expected = read(config_dir/'experiment_contract.json')['source_manifest']
    require(source_manifest() == expected,'Scientific source manifest mismatch')
    contract = read(RESULTS/'contract.json')
    for name,want in contract['source_contracts']['original']['extension'].items():
        require(hashlib.sha256((RUN/name).read_bytes()).hexdigest()==want,f'Unexpected runner: {name}')


def branches(engine, policy):
    import numpy as np

    def step(states, h, merge):
        children = {}
        for record, state in states.items():
            action = policy.action({'measurement_sign':list(record),'actions':[]}, h-1)
            for sign,new_state in zip((1,-1),engine.instrument(state,action,h)):
                if engine.config.bath_reset=='each_half_round':
                    new_state=engine.reset_pseudomode(new_state)
                key=record+(sign,)
                if merge:
                    key=key[-3:]
                children[key]=children[key]+new_state if key in children else new_state
        return children

    full = merged = {():engine.initial_choi()}
    output=[]
    for h in range(1,7):
        full,merged = step(full,h,False),step(merged,h,True)
        error=float(np.linalg.norm(sum(full.values())-sum(merged.values()),'fro'))
        require(error<=1e-12,'Full enumeration and grouped propagation disagree')
        output.append(dict(half_round=h,full_records=len(full),suffix_classes=len(merged),frobenius_difference=error))
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('encoding','branch-check','smoke','search','paper'))
    parser.add_argument('--environment',choices=('retained','reset'),default='retained')
    parser.add_argument('--case')
    parser.add_argument('--seed',type=int,choices=(2,24,52),default=2)
    parser.add_argument('--setting',default='main')
    parser.add_argument('--samples',type=int,choices=(2,4,8),default=2)
    parser.add_argument('--backend',choices=('numpy','cuda'))
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    backend=args.backend or ('cuda' if args.mode in ('search','paper') else 'numpy')
    if args.mode in ('encoding','branch-check','smoke') and backend!='numpy':
        parser.error('This check uses the NumPy reference backend')
    if args.mode=='paper' and backend!='cuda':
        parser.error('Full audit replay uses the archived CUDA runner')
    args.out=args.out.resolve()
    require(not args.out.is_relative_to(ROOT),'Write replay outputs outside the packaged evidence directory')
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key]='1'
    os.environ['TAAS_JOINT_BACKEND']=backend
    os.environ['TAAS_GPU_RHS_BATCH']='4' if args.mode=='search' else '1'
    os.environ['TAAS_RELEASE_ROOT']=str(RELEASE)
    sys.path[:0]=[str(RELEASE),str(RUN),str(STREAM)]
    from controlled_compare.model import CoordinatePolicy
    from controlled_compare.physics import make_engine
    from nm_taas_s4.lifetime.encoding import envelope_encoding
    from nm_taas_s4.memory.pipeline import fingerprint, write_json

    cfg_dir=ROOT/'S1_policies'/args.environment
    config=read(cfg_dir/'config.json')
    verify_engine(cfg_dir)
    if args.mode=='encoding':
        diag=[envelope_encoding(n,config['memory']['Delta']).metadata for n in (32,320,384,448)]
        write_json(args.out,diag)
        return
    if args.mode=='search':
        from controlled_compare.search import Runner
        fresh=Runner(config,'taas',args.seed,args.out).run()
        write_json(args.out/'search_result.json',fresh)
        return

    case=args.case or f'taas_{args.seed}'
    summary=read(RESULTS/'FAST_VALIDATION_ACCEPTED.json')
    audit=next((r for r in summary['audits'] if (r['environment'],r['case'])==(args.environment,case)),None)
    require(audit is not None,f'Unknown case: {args.environment}/{case}')
    n,p,q=audit['settings'][args.setting]
    filename=f'N{n}_P{p}_Q{q}_S{args.samples}'
    original_case=RESULTS/'cases'/args.environment/case/filename
    saved=read(original_case/'contract.json')
    policy=saved['policy']
    if args.mode=='paper':
        import run_fast
        import stream_cuda

        for name,want in read(RESULTS/'execution_profiles/host_branches_streamed_cuda_v1.json')['implementation'].items():
            require(hashlib.sha256((STREAM/name).read_bytes()).hexdigest()==want,f'Unexpected CUDA extension: {name}')
        stream_cuda.install(run_fast)
        identity=fingerprint(dict(purpose='frozen replay',profile='paper4',backend=backend,contract=saved))
        replay=run_fast.run_case(args.out,identity,args.environment,{'config':config},policy,(n,p,q),args.samples,4)
        old=read(original_case/'evaluation.json')
        new=replay['result']
        require(len(old['rows'])==len(new['rows']) and
                all(a['time']==b['time'] for a,b in zip(old['rows'],new['rows'])),'Replay changed the observation grid')
        delta=max(abs(a['entanglement_fidelity']-b['entanglement_fidelity']) for a,b in zip(old['rows'],new['rows']))
        result=dict(environment=args.environment,case=case,setting=args.setting,samples=args.samples,
                    max_abs_Fe_difference=delta,archive_relative_path=str(original_case.relative_to(ROOT)))
        write_json(args.out/'cases'/args.environment/case/filename/'comparison_to_archive.json',result)
        print(result)
        return
    compact=dict(saved['memory'],N=10,pseudomode_fock_dim=2,half_rounds=6)
    control=CoordinatePolicy(tuple(policy['architecture']),tuple(policy['params']),config['max_action'],config['feature_scale'])
    if args.mode=='branch-check':
        write_json(args.out,dict(environment=args.environment,case=case,N_C=10,N_P=2,
                                 rows=branches(make_engine(compact),control)))
        return
    fixed=case=='standard_sbs'
    engine=make_engine(compact,fixed=fixed)
    data=(engine.evaluate(store_choi=True) if fixed else
          engine.evaluate(control,store_choi=True,no_qec=case=='no_qec_same_time'))
    import numpy as np
    direct=[]
    for item in data['chois']:
        marginal=np.trace(item['logical_block'].reshape(2,2,2,2),axis1=1,axis2=3)-np.eye(2)/2
        value=max(0.0,float(np.linalg.eigvalsh((marginal+marginal.conj().T)/2)[-1]))
        row=data['rows'][item['half_round']]
        require(math.isclose(value,tni(row),rel_tol=0,abs_tol=1e-12),'TNI reconstruction mismatch')
        direct.append(dict(half_round=item['half_round'],direct_TNI=value,population_based_TNI=tni(row)))
    write_json(args.out,dict(environment=args.environment,case=case,config=compact,
                             rows=data['rows'],chois=data['chois'],TNI_smoke=direct))


if __name__=='__main__':
    main()


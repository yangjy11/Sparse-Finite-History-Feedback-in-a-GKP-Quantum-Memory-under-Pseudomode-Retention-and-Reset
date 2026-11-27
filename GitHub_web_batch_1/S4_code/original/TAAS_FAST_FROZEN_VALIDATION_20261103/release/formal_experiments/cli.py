import argparse
import copy
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
import numpy as np
import scipy
from controlled_compare.diagnostics import diagnose_environment
from controlled_compare.physics import physics_config
from controlled_compare.run import read
from nm_taas_s4.memory.pipeline import write_json
from .workflow import ROOT,run_one,formal_validate,audit_plan
from nm_taas_s4.memory.gpu_runtime import cuda_enabled, require_cuda, execution_contract


def verify_bundle(root=ROOT):
    manifest=read(root/'BUNDLE_MANIFEST.json')
    for name,info in manifest['files'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root.resolve()):raise ValueError('manifest path escapes bundle')
        data=path.read_bytes()
        if len(data)!=info['bytes'] or hashlib.sha256(data).hexdigest()!=info['sha256']:
            raise ValueError('bundle file differs: '+name)
    return {'verified':True,'files':len(manifest['files'])}


def doctor(cfg):
    formal_validate(cfg)
    dims={key:(cfg[key]['N'],cfg[key]['pseudomode_fock_dim']) for key in ('memory','test_memory')}
    corner=dict(cfg['test_memory'],**audit_plan(cfg)['corner'])
    dims['largest_audit']=(corner['N'],corner['pseudomode_fock_dim'])
    arrays={name:{'N':n,'Np':p,'one_gate_joint_matrix_MiB':16*(4*n*p)**2/2**20,
                  'eight_between_round_branch_matrices_MiB':8*16*(2*n*p)**2/2**20}
            for name,(n,p) in dims.items()}
    result={'python':sys.version,'platform':platform.platform(),'logical_cpu_count':os.cpu_count(),
        'numpy':np.__version__,'scipy':scipy.__version__,'CUDA_required':False,'CUDA_implemented':False,
        'torch_imported':'torch' in sys.modules,'cpu_backend_imports_passed':True,
        'main_experiment':{'seeds':cfg['outer_seeds'],'structures_per_search':24,'half_rounds':76,'H':369.1,
                           'trainer':cfg['trainer'],'total_training_requests':2016,
                           'distinct_nonzero_trial_points_upper_bound':1728,'zero_policy_points':6},
        'audit_cases':32,'array_storage_lower_bounds':arrays,
        'memory_note':'These are array lower bounds, not peak RSS. Sparse generator, expm buffers and gates add memory.',
        'practical_start':'CPU only; begin with training workers 1-3, evaluation workers 1, BLAS threads 1. 32 GB RAM is a conservative planning recommendation, not a measured minimum.',
        'runtime_note':'Full 76-half-round search plus high-cutoff audits can require days; benchmark on the target CPU. Pilot runtime is not a formal ETA.'}
    result['execution']=execution_contract()
    for label,name in (('container_memory_limit','memory.max'),('container_memory_current','memory.current')):
        path=Path('/sys/fs/cgroup')/name
        if path.is_file(): result[label]=path.read_text().strip()
    result['CUDA_implemented']=True
    result['CUDA_required']=cuda_enabled()
    if cuda_enabled():
        torch,device=require_cuda()
        free,total=torch.cuda.mem_get_info(device)
        result['gpu']={'torch':torch.__version__,'cuda':torch.version.cuda,'device':str(device),
            'name':torch.cuda.get_device_name(device),'free_GiB':free/2**30,'total_GiB':total/2**30}
        result['torch_imported']=True
        result['practical_start']='Single CUDA process, complex128. GPU RHS batch=4. Measure peak GPU and container RAM; no-card mode is unsupported.'
    print(json.dumps(result,ensure_ascii=False,indent=2));return result


def smoke_config(base):
    cfg=copy.deepcopy(base)
    cfg['memory'].update(N=4,pseudomode_fock_dim=2,half_rounds=4)
    cfg['test_memory'].update(N=6,pseudomode_fock_dim=3,half_rounds=4)
    cfg['trainer'].update(episodes=1,population=2)
    cfg['numerical_acceptance_for_reporting'].update(fock_cutoffs=[6,8],pseudomode_cutoffs=[3,4])
    cfg['scope']='pipeline_test_only; not performance evidence'
    return cfg


def main():
    parser=argparse.ArgumentParser(description='Formal CPU/CUDA joint-pseudomode experiment; original physics and search budget.')
    parser.add_argument('--stage',choices=['doctor','verify','gpu-check','benchmark','diagnose','smoke','preflight','search','test','audit','report','all'],default='doctor')
    parser.add_argument('--backend',choices=['numpy','cuda'],default=os.environ.get('TAAS_JOINT_BACKEND','numpy'))
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--gpu-rhs-batch',type=int,choices=range(1,17),default=4)
    parser.add_argument('--cuda-graphs',choices=['on','off'],default='on')
    parser.add_argument('--scenario',choices=['retained','reset','both'],default='retained')
    parser.add_argument('--config',type=Path,help='custom single-scenario config; output contract prevents mixed resumes')
    parser.add_argument('--output',type=Path,default=Path('results_formal'))
    parser.add_argument('--workers',type=int,default=1,help='CUDA uses one resident process; CPU may increase')
    parser.add_argument('--eval-workers',type=int,default=1,help='memory-heavy evaluation jobs; default 1')
    parser.add_argument('--blas-threads',type=int,default=1)
    args=parser.parse_args()
    if min(args.workers,args.eval_workers,args.blas_threads)<1:parser.error('worker/thread counts must be positive')
    if args.config and args.scenario=='both':parser.error('a custom config requires one explicit scenario')
    if args.stage=='verify':
        print(json.dumps(verify_bundle()));return 0
    os.environ['TAAS_JOINT_BACKEND']=args.backend
    os.environ['TAAS_CUDA_DEVICE']=args.device
    os.environ['TAAS_GPU_RHS_BATCH']=str(args.gpu_rhs_batch)
    os.environ['TAAS_CUDA_GRAPHS']='1' if args.cuda_graphs=='on' else '0'
    if cuda_enabled():
        require_cuda()
        if args.workers!=1 or args.eval_workers!=1:
            parser.error('CUDA requires --workers 1 --eval-workers 1 to prevent duplicated resident GPU contexts')
    if args.stage=='gpu-check':
        from .gpu_validation import validate_gpu
        validate_gpu(args.output.resolve())
        return 0
    scenarios=['retained','reset'] if args.scenario=='both' else [args.scenario]
    exit_code=0
    for scenario in scenarios:
        filename='controlled_pseudomode_full24.json' if scenario=='retained' else 'controlled_pseudomode_reset_full24.json'
        cfg=read(args.config or ROOT/'configs'/filename)
        expected='never' if scenario=='retained' else 'each_half_round'
        if any(cfg[key]['bath_reset']!=expected for key in ('memory','test_memory')):
            parser.error('scenario label does not match bath_reset in config')
        formal_validate(cfg)
        output=args.output.resolve()/scenario
        if args.stage=='doctor':doctor(cfg);continue
        if args.stage=='benchmark':
            if cuda_enabled():
                from .gpu_benchmark import benchmark_gpu
                benchmark_gpu(cfg,output/'timing_only');continue
            from .benchmark import benchmark
            benchmark(cfg,output/'timing_only');continue
        if args.stage=='diagnose':
            result=diagnose_environment(physics_config(cfg['test_memory']))
            write_json(output/'independent_environment_diagnostic.json',result)
            print(json.dumps({k:result[k] for k in ('physicality_passed','nonmarkovian_memory_witness_passed','BLP_backflow_detected')}))
            if not result['physicality_passed'] or (scenario=='retained' and not result['nonmarkovian_memory_witness_passed']):exit_code=2
            continue
        if args.stage=='smoke':
            # Separate folder and explicit non-formal scope; no small settings
            # can silently become the formal experiment's output contract.
            result=run_one(smoke_config(cfg),args.output.resolve()/('SMOKE_'+scenario),'all',
                           args.workers,args.eval_workers,formal=False)
            print(json.dumps(result));continue
        result=run_one(cfg,output,args.stage,args.workers,args.eval_workers,formal=True)
        print(json.dumps(result))
        if args.stage in ('all','audit','report') and not result['numerical_acceptance_passed']:exit_code=2
    if args.scenario=='both' and args.stage in ('all','report','smoke'):
        from .report import export_paired_scenarios
        names=('SMOKE_retained','SMOKE_reset') if args.stage=='smoke' else ('retained','reset')
        export_paired_scenarios(args.output.resolve(),*names)
    return exit_code

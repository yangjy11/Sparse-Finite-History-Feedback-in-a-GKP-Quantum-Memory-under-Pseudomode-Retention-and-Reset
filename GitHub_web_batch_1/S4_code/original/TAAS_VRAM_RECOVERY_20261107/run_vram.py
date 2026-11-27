"""Resume the cavity validation using streamed GPU kernels for large joint states."""
import argparse
import fcntl
import os
import sys
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    args=parser.parse_args()
    project=args.project.resolve()
    cavity=project.parent/'TAAS_CAVITY_RECOVERY_20261106'
    os.environ['TAAS_RELEASE_ROOT']=str(project/'release')
    os.environ['TAAS_JOINT_BACKEND']='cuda'
    os.environ['TAAS_GPU_RHS_BATCH']='1'
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key]='1'
    sys.path[:0]=[str(project),str(cavity)]
    import run_fast as runner
    import run_cavity
    import stream_cuda
    if runner.old.sha(Path(run_cavity.__file__))!='e3778006415c2d68eb5b09578d1ffac096b4b905dc99d357ef49cb7c940ab754':
        raise ValueError('unexpected cavity validation driver')
    out=project/'results_cavity_recovered'
    summary=runner.read(out/'MAIN_RESULTS_PROVISIONAL.json')
    if len(summary['metrics'])!=22 or len(summary['paired'])!=6:
        raise ValueError('expected the full provisional result before audit continuation')
    profiles=out/'execution_profiles'
    profiles.mkdir(exist_ok=True)
    with (profiles/'streamed.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        directory=Path(__file__).resolve().parent
        profile=dict(implementation={p:runner.old.sha(directory/p) for p in ('run_vram.py','stream_cuda.py','host_loop.py')},
                     scientific_contract=runner.fingerprint(runner.read(out/'contract.json')),
                     threshold_N_times_P=2560,storage='CPU inactive branches, CUDA complex128 evolution')
        path=profiles/'host_branches_streamed_cuda_v1.json'
        if path.exists() and runner.read(path)!=profile:
            raise ValueError('execution profile differs')
        runner.save(path,profile)
        stream_cuda.install(runner)
        print('Resuming numerical audit with streamed CUDA kernels',flush=True)
        return run_cavity.execute(runner,project,'audit',4)


if __name__=='__main__':
    raise SystemExit(main())

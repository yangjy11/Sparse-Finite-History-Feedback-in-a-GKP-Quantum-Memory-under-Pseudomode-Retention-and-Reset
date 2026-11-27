"""CPU/CUDA entry point; set execution choices before numerical imports."""
import argparse
import os


def main():
    preliminary=argparse.ArgumentParser(add_help=False)
    preliminary.add_argument('--blas-threads',type=int,default=1)
    preliminary.add_argument('--backend',choices=['numpy','cuda'],default='cuda')
    preliminary.add_argument('--device',default='cuda:0')
    preliminary.add_argument('--gpu-rhs-batch',type=int,default=4)
    preliminary.add_argument('--cuda-graphs',choices=['on','off'],default='on')
    options,_=preliminary.parse_known_args()
    if options.blas_threads<1:raise SystemExit('--blas-threads must be positive')
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name]=str(options.blas_threads)
    os.environ.setdefault('PYTHONUTF8','1')
    os.environ['TAAS_JOINT_BACKEND']=options.backend
    os.environ['TAAS_CUDA_DEVICE']=options.device
    os.environ['TAAS_GPU_RHS_BATCH']=str(options.gpu_rhs_batch)
    os.environ['TAAS_CUDA_GRAPHS']='1' if options.cuda_graphs=='on' else '0'
    try:
        from formal_experiments.cli import main as execute
    except ModuleNotFoundError as error:
        raise SystemExit(f'Missing dependency {error.name}. Run: python -m pip install -r requirements-cpu.txt') from error
    return execute()


if __name__=='__main__':
    raise SystemExit(main())

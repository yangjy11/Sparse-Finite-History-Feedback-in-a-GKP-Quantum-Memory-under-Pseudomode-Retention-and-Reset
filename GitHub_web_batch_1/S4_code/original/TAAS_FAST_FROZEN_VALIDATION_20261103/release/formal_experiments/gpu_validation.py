"""Independent SciPy comparisons for the new CUDA execution path."""
import gc
import os
import time
from dataclasses import replace
from pathlib import Path
import numpy as np
from nm_taas_s4.memory.gpu_runtime import require_cuda
from nm_taas_s4.memory.pseudomode_channel import PseudomodeChannelConfig, JointPseudomodeNoise
from nm_taas_s4.memory.pseudomode_cuda import CudaJointNoise
from nm_taas_s4.memory.pipeline import write_json, fingerprint, source_manifest
from controlled_compare.physics import PseudomodeCoordinateEngine, PseudomodeFixedEngine
from controlled_compare.gpu_engine import CudaCoordinateEngine, CudaFixedEngine
from controlled_compare.model import CoordinatePolicy
from .workflow import compare_results


def validate_gpu(output):
    torch,device = require_cuda()
    output = Path(output); output.mkdir(parents=True,exist_ok=True)
    checks = []; started = time.perf_counter()
    rng = np.random.default_rng(20261030)
    cfg = PseudomodeChannelConfig(N=6,pseudomode_fock_dim=3,half_rounds=6,
        coupling_strength=.08,damping_rate=.12,thermal_occupation=.08,
        pseudomode_detuning=.09,loss_rate=.003,number_dephasing_rate=.002)

    def record(name,error,tolerance):
        if not np.isfinite(error) or error > tolerance:
            raise AssertionError(f'{name}: {error} > {tolerance}')
        checks.append({'check':name,'max_abs_error':float(error),'tolerance':tolerance,'passed':True})
        print('GPU CHECK '+name+' '+str(error),flush=True)

    cpu,gpu = JointPseudomodeNoise(cfg),CudaJointNoise(cfg)
    d=cpu.dim
    # Arbitrary non-Hermitian off-diagonal reference blocks, not only densities.
    x=rng.normal(size=(2*d,2*d))+1j*rng.normal(size=(2*d,2*d))
    for duration in (0.,.1,.5,1.,2.3,4.9,19.6):
        record('linear_noise_'+str(duration),np.max(abs(cpu.evolve(x,duration)-gpu.evolve(x,duration))),2e-11)
    # Test generator algebra independently of the exponential routine.
    block=x[:d,:d]
    tensor=torch.as_tensor(block.reshape(1,6,3,6,3),device=device)
    derivative=torch.empty_like(tensor);gpu.rhs_into(tensor,derivative)
    reference=(cpu.generator@block.T.reshape(-1)).reshape(d,d).T
    record('generator_all_terms',np.max(abs(reference-derivative.cpu().numpy().reshape(d,d))),2e-13)
    split=CudaJointNoise(replace(cfg,exact_noise_partitions=2))
    record('noise_partition',np.max(abs(gpu.evolve(x,4.9)-split.evolve(x,4.9))),2e-11)
    y=.3*x+.7j*x.T
    record('linearity',np.max(abs(gpu.evolve(y,2.3)-(.3*gpu.evolve(x,2.3)+.7j*gpu.evolve(x.T,2.3)))),2e-11)
    del cpu,gpu,split;gc.collect();torch.cuda.empty_cache()

    zero=CoordinatePolicy((0,),(0.,))
    latest=CoordinatePolicy((2,30),(.3,-.4))
    history=CoordinatePolicy((2,30,31,60),(.3,-.4,.2,.5))
    for reset in ('never','each_half_round'):
        settings=replace(cfg,bath_reset=reset)
        for name,policy,fixed,idle in [('fixed',None,True,False),('zero',zero,False,False),
                                      ('MF',latest,False,False),('TAAS',history,False,False),
                                      ('idle',zero,False,True)]:
            cpu=(PseudomodeFixedEngine if fixed else PseudomodeCoordinateEngine)(settings)
            gpu=(CudaFixedEngine if fixed else CudaCoordinateEngine)(settings)
            a=cpu.evaluate(policy,store_choi=True,no_qec=idle)
            b=gpu.evaluate(policy,store_choi=True,no_qec=idle)
            differences=compare_results(a,b)
            record(reset+'_'+name+'_curves',max(differences.values()),2e-10)
            record(reset+'_'+name+'_decoded',max(np.max(abs(u['decoded']-v['decoded'])) for u,v in zip(a['chois'],b['chois'])),2e-10)
            record(reset+'_'+name+'_Born_weights',max(np.max(abs(np.array(u['controller_state_weights'])-v['controller_state_weights'])) for u,v in zip(a['branch_weights'],b['branch_weights'])),2e-10)
            record(reset+'_'+name+'_trace',max(r['joint_trace_error'] for r in b['rows']),2e-10)
            del cpu,gpu;gc.collect();torch.cuda.empty_cache()
    # Full 76-half temporal horizon at small Hilbert dimension (not a formal run).
    small=replace(cfg,N=4,pseudomode_fock_dim=2,half_rounds=76)
    a=PseudomodeCoordinateEngine(small).evaluate(latest)
    engine=CudaCoordinateEngine(small);b=engine.evaluate(latest)
    record('76_half_round_small_dimension',max(compare_results(a,b).values()),2e-10)
    del engine;gc.collect();torch.cuda.empty_cache()
    report={'passed':True,'checks':checks,'torch':torch.__version__,'cuda':torch.version.cuda,
            'device':torch.cuda.get_device_name(device),'seconds':time.perf_counter()-started,
            'source_sha256':fingerprint(source_manifest()),'scope':'kernel and small-channel CPU/GPU parity; not formal convergence or full-search identity',
            'graphs':os.environ.get('TAAS_CUDA_GRAPHS','1'),'rhs_batch':os.environ.get('TAAS_GPU_RHS_BATCH','4')}
    write_json(output/'gpu_validation.json',report)
    return report

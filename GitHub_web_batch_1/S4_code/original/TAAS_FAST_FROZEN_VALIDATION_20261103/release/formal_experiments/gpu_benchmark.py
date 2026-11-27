"""Matched CPU/GPU workloads with explicit cold/warm timings and peak VRAM."""
import gc
import time
from pathlib import Path
from nm_taas_s4.memory.pipeline import write_json,source_manifest,fingerprint
from nm_taas_s4.memory.gpu_runtime import require_cuda
from controlled_compare.physics import PseudomodeCoordinateEngine,physics_config
from controlled_compare.gpu_engine import CudaCoordinateEngine
from controlled_compare.model import CoordinatePolicy
from .workflow import compare_results


def benchmark_gpu(cfg,output):
    torch,device=require_cuda();output=Path(output);records=[]
    probes=[('training_zero',cfg['memory'],8,(0,),(0.,)),
            ('training_history3',cfg['memory'],8,(15,16,31,46),(.4,.1,.1,-.1)),
            ('test_zero',cfg['test_memory'],2,(0,),(0.,)),
            ('corner_zero',dict(cfg['test_memory'],N=128,pseudomode_fock_dim=12),2,(0,),(0.,))]
    for name,memory,half,ids,weights in probes:
        print('MATCHED BENCHMARK '+name,flush=True)
        physics=physics_config(dict(memory,half_rounds=half));policy=CoordinatePolicy(ids,weights)
        start=time.perf_counter();cpu=PseudomodeCoordinateEngine(physics)
        cpu_init=time.perf_counter()-start
        start=time.perf_counter();reference=cpu.evaluate(policy)
        cpu_seconds=time.perf_counter()-start
        del cpu;gc.collect()
        torch.cuda.empty_cache();torch.cuda.synchronize()
        start=time.perf_counter();gpu=CudaCoordinateEngine(physics);torch.cuda.synchronize()
        gpu_init=time.perf_counter()-start
        start=time.perf_counter();result=gpu.evaluate(policy);torch.cuda.synchronize()
        gpu_cold=time.perf_counter()-start
        start=time.perf_counter();warm=gpu.evaluate(policy);torch.cuda.synchronize()
        gpu_warm=time.perf_counter()-start
        difference=max(compare_results(reference,result).values())
        repeat_difference=max(compare_results(reference,warm).values())
        if max(difference,repeat_difference)>2e-10: raise AssertionError('benchmark CPU/GPU parity failure')
        record={'name':name,'N':physics.N,'Np':physics.pseudomode_fock_dim,'half_rounds':half,
                'cpu_init_seconds':cpu_init,'cpu_evaluate_seconds':cpu_seconds,
                'gpu_init_seconds':gpu_init,'gpu_cold_seconds':gpu_cold,'gpu_warm_seconds':gpu_warm,
                'warm_speedup':cpu_seconds/gpu_warm,'cold_speedup':(cpu_init+cpu_seconds)/(gpu_init+gpu_cold),
                'max_cpu_gpu_curve_error':max(difference,repeat_difference),
                'gpu_peak_allocated_bytes':warm['resource']['gpu_peak_allocated_bytes'],
                'gpu_peak_reserved_bytes':warm['resource']['gpu_peak_reserved_bytes']}
        records.append(record)
        write_json(output/'gpu_benchmark.json',{'records':records,'device':torch.cuda.get_device_name(device),
            'torch':torch.__version__,'cuda':torch.version.cuda,'source_sha256':fingerprint(source_manifest()),
            'scope':'short matched-workload timing and numerical comparison, NOT full formal runtime',
            'CPU_threads':1,'full_formal_runtime_measured':False})
        print(record,flush=True)
        del gpu;gc.collect();torch.cuda.empty_cache()
    return records

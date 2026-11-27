"""Timing probes only, never a policy selection or performance ranking."""
import time
from pathlib import Path
from controlled_compare.physics import make_engine
from controlled_compare.model import CoordinatePolicy
from nm_taas_s4.memory.pipeline import write_json,fingerprint,source_manifest


def benchmark(cfg,output):
    output=Path(output);records=[]
    probes=[('training_zero',cfg['memory'],8,(0,),(0.,)),
            ('training_latest',cfg['memory'],8,(15,16),(.4,.1)),
            ('training_history3',cfg['memory'],8,(15,16,31,46),(.4,.1,.1,-.1)),
            ('test_dimensions_zero',cfg['test_memory'],2,(0,),(0.,))]
    identity={'config':cfg,'source_manifest':source_manifest(),'scope':'timing-only hand-specified probes'}
    for name,memory,half,ids,weights in probes:
        print('BENCHMARK START '+name,flush=True)
        short=dict(memory,half_rounds=half)
        start=time.perf_counter();engine=make_engine(short)
        init=time.perf_counter()-start
        result=engine.evaluate(CoordinatePolicy(ids,weights),store_choi=False)
        records.append({'probe':name,'N':short['N'],'Np':short['pseudomode_fock_dim'],
            'half_rounds':half,'engine_initialization_seconds':init,'total_seconds':time.perf_counter()-start,
            'instrument_nodes':result['resource']['instrument_nodes'],
            'max_controller_states':result['resource']['max_controller_states_used'],
            'max_trace_error':max(r['joint_trace_error'] for r in result['rows'])})
        write_json(output/'cpu_benchmark.json',{'identity_sha256':fingerprint(identity),'identity':identity,
            'completed_probes':records,'formal_runtime_measured':False,
            'warning':'Do not equate a short probe or its simple linear extrapolation with a full formal runtime.'})
        print(str(records[-1]),flush=True)
    return records

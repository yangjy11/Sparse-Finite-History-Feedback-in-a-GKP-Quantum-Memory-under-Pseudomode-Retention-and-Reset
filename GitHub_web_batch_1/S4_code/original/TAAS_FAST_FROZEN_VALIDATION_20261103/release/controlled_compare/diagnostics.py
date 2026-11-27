"""Independent open-loop bath witnesses, not controller performance measures."""
import argparse
from dataclasses import asdict, replace
from pathlib import Path
import json
import numpy as np
from nm_taas_s4.memory.engine import elapsed_time
from nm_taas_s4.memory.pipeline import write_json, fingerprint
from nm_taas_s4.memory.pseudomode_channel import JointPseudomodeNoise, partial_trace_p
from .physics import physics_config


def distance(a,b):
    delta = a-b
    return float(np.abs(np.linalg.eigvalsh((delta+delta.conj().T)/2)).sum()/2)


def invariants(rho):
    return {'trace_error':float(abs(np.trace(rho)-1)),
        'hermiticity_error':float(np.linalg.norm(rho-rho.conj().T,'fro')),
        'minimum_eigenvalue':float(np.linalg.eigvalsh((rho+rho.conj().T)/2)[0])}


def _probe(config,horizon,samples):
    noise = JointPseudomodeNoise(config)
    n,m = config.N,config.pseudomode_fock_dim
    zero,one = np.eye(n,dtype=complex)[:2]
    dm = lambda x: np.outer(x,x.conj())
    bath = noise.thermal_state
    left,right = (np.kron(dm(x),bath) for x in (zero,one))
    times = np.linspace(0,horizon,samples+1)
    distances = [1.]
    max_trace,max_herm,min_eig = 0.,0.,0.
    for dt in np.diff(times):
        left,right = noise.evolve(left,dt),noise.evolve(right,dt)
        distances.append(distance(partial_trace_p(left,n,m),partial_trace_p(right,n,m)))
        for state in (left,right):
            inv=invariants(state)
            max_trace=max(max_trace,inv['trace_error']);max_herm=max(max_herm,inv['hermiticity_error'])
            min_eig=min(min_eig,inv['minimum_eigenvalue'])
    # Prepare two histories; then replace C by the same vacuum and forget
    # all controller data. Only the environmental marginal carries the past.
    past_duration = min(2/config.damping_rate,horizon/3)
    future_duration = past_duration
    futures,reset_futures,break_inputs = [],[],[]
    for sign in (1,-1):
        psi = (zero+sign*one)/np.sqrt(2)
        past = noise.evolve(np.kron(dm(psi),bath),past_duration)
        pm = np.einsum('apaq->pq',past.reshape(n,m,n,m))
        if config.bath_reset=='each_half_round':
            pm=bath.copy()
        broken = np.kron(dm(zero),pm)
        break_inputs.append(partial_trace_p(broken,n,m))
        futures.append(partial_trace_p(noise.evolve(broken,future_duration),n,m))
        reset_futures.append(partial_trace_p(noise.evolve(np.kron(dm(zero),bath),future_duration),n,m))
    return {'N':n,'pseudomode_fock_dim':m,'partitions':config.exact_noise_partitions,
        'times':times.tolist(),'trace_distances':distances,
        'causal_break':{'past_states':'(|0> +/- |1>)/sqrt(2)',
            'reprepared_cavity':'|0><0|','future_controls':'none; no controller state',
            'past_duration':past_duration,'future_duration':future_duration,
            'system_distance_immediately_after_break':distance(*break_inputs),
            'future_trace_distance':distance(*futures),
            'future_distance_if_bath_also_reset':distance(*reset_futures)},
        'max_trace_error':max_trace,'max_hermiticity_error':max_herm,'minimum_eigenvalue':min_eig}


def diagnose_environment(config,samples=120):
    config.validate()
    if isinstance(samples,bool) or not isinstance(samples,int) or samples<4:
        raise ValueError('at least four diagnostic time intervals required')
    horizon=elapsed_time(config.half_rounds)
    # Vacuum, passive coupling and <=1 initial excitation make this sector
    # invariant. For nonzero temperature these are explicit cutoff probes only.
    small=replace(config,N=4,pseudomode_fock_dim=max(2,min(config.pseudomode_fock_dim,4)))
    fine=replace(small,N=6,pseudomode_fock_dim=small.pseudomode_fock_dim+2,
                 exact_noise_partitions=2*config.exact_noise_partitions)
    a,b=_probe(small,horizon,samples),_probe(fine,horizon,2*samples)
    error=max(float(np.max(np.abs(np.array(a['trace_distances'])-np.array(b['trace_distances'])[::2]))),
              abs(a['causal_break']['future_trace_distance']-b['causal_break']['future_trace_distance']))
    numerical=max(error,a['max_trace_error'],b['max_trace_error'],a['max_hermiticity_error'],
                  b['max_hermiticity_error'],abs(min(0,a['minimum_eigenvalue'],b['minimum_eigenvalue'])))
    tolerance=max(1e-8,100*numerical)
    increments=np.diff(b['trace_distances'])
    blp=float(increments[increments>tolerance].sum())
    causal=b['causal_break']['future_trace_distance']
    physical=numerical<1e-7 and b['causal_break']['system_distance_immediately_after_break']<1e-10
    witness=physical and (causal>tolerance or blp>tolerance)
    return {'diagnostic':'independent_environment_memory_v1','physics_config':asdict(config),
        'physics_config_sha256':fingerprint(asdict(config)),'feedback_enabled':False,
        'diagnostic_sector':'vacuum/one excitation is exact for zero-temperature passive noise; thermal runs use cutoff comparison',
        'scope':'witness of environment-mediated memory, not proof of quantum-only memory or TAAS advantage',
        'coarse':a,'fine':b,'cutoff_partition_and_grid_error':error,'physicality_passed':physical,
        'witness_tolerance':tolerance,'sampled_BLP_lower_bound':blp,
        'BLP_backflow_detected':physical and blp>tolerance,
        'causal_break_memory_detected':physical and causal>tolerance,
        'nonmarkovian_memory_witness_passed':bool(witness),
        'zero_BLP_interpretation':'no backflow detected for this pair/window; not a proof of Markovianity',
        'references':['10.1103/PhysRevResearch.2.043058','10.1103/PhysRevLett.103.210401',
                      '10.1103/PhysRevLett.120.040405','10.1103/PRXQuantum.2.030201']}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args()
    settings=json.loads(Path(args.config).read_text(encoding='utf-8'))
    result=diagnose_environment(physics_config(settings['test_memory']))
    write_json(args.output,result)
    print(json.dumps({k:result[k] for k in ('nonmarkovian_memory_witness_passed',
        'causal_break_memory_detected','BLP_backflow_detected','sampled_BLP_lower_bound','witness_tolerance')}))
    if not result['physicality_passed']:
        raise SystemExit('diagnostic convergence/physicality failed')


if __name__=='__main__':
    main()

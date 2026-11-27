"""Full controller branches stored on the host between sequential CUDA operations."""
from dataclasses import asdict
import numpy as np
from checkpoint import load_checkpoint,save_checkpoint
from nm_taas_s4.memory.pipeline import fingerprint
from nm_taas_s4.memory.pseudomode_channel import MODEL

def evaluate_resumable(self,policy,seed=0,store_choi=False,no_qec=False):
    if not getattr(policy,'target_independent',False):
        raise ValueError('record-only policy required')
    c = self.config
    self._is_no_qec = no_qec
    mem,recurrent = self.memory_length(policy)
    initial = self.initial_choi()
    # The shared checkpoint loader uses engine.device as its destination.
    # Reuse its checksum/shape checks while loading all branches directly to RAM.
    from types import SimpleNamespace
    loader = SimpleNamespace(config=c, torch=self.torch, device='cpu')
    resumed = load_checkpoint(loader,self.checkpoint_dir,self.identity)
    if resumed:
        self.snapshots, self.step, self.rows_seen = loader.snapshots, loader.step, loader.rows_seen
        states,rows,weights=(resumed[k] for k in ('states','rows','weights'))
        control_sum,max_action,instrument_nodes,max_states=(resumed[k] for k in ('control_sum','max_action','instrument_nodes','max_states'))
        start_step=resumed['step'];chois=[]
    else:
        states = {((),b''):(initial.cpu(),(),())}
        rows = [self._row(initial,0,1,0.,0.)[0]]
        chois,weights = [],[]
        control_sum,max_action,instrument_nodes,max_states = 0.,0.,0,1
        start_step=0
    del resumed
    for step in range(start_step+1,c.half_rounds+1):
        children,control = {},0.
        for parent_key in tuple(states):
            host_state,signs,old_action = states.pop(parent_key)
            state = host_state.to(self.device)
            del host_state
            action = np.zeros(15) if no_qec else policy.action(
                {'measurement_sign':list(signs),'actions':[list(old_action)] if old_action else []},step-1)
            if action.shape != (15,) or not np.all(np.isfinite(action)):
                raise ValueError('invalid control')
            control += self.state_trace(state)*float(np.mean(action**2))
            max_action = max(max_action,float(np.max(abs(action))))
            outcomes = [self.noise(state,1.6 if step==1 else 4.9)] if no_qec else self.instrument(state,action,step)
            instrument_nodes += 1
            for sign,child in zip((1,-1),outcomes):
                weight = self.state_trace(child)
                if weight < -c.physicality_tolerance:
                    raise FloatingPointError('negative Born weight')
                # Retain zero/tiny branches too: no probability threshold or renormalization.
                if c.bath_reset == 'each_half_round':
                    child = self.reset_pseudomode(child)
                recent = (signs+(sign,))[-mem:] if mem and not no_qec else ()
                previous = tuple(float(x) for x in action) if recurrent and not no_qec else ()
                key = (recent,np.asarray(previous,dtype=float).tobytes())
                if key in children:
                    child = children[key][0].to(self.device) + child
                children[key] = (child.cpu(),recent,previous)
            del state, outcomes, child
        if len(children) > c.max_controller_states:
            raise RuntimeError('controller-state cap exceeded; no pruning or silent fallback')
        states = children
        max_states = max(max_states,len(states))
        joint = sum((item[0].to(self.device) for item in states.values()),self.state_zeros_like(initial))
        row,decoded,block = self._row(joint,step,len(states),control,max_action)
        del joint
        if (abs(row['choi_trace']-1)>c.physicality_tolerance
                or row['choi_min_eigenvalue'] < -c.physicality_tolerance
                or row['trace_preservation_error_frobenius']>c.physicality_tolerance):
            raise FloatingPointError('unconditional joint channel violates physicality tolerance')
        rows.append(row); control_sum += control
        if store_choi:
            chois.append({'half_round':step,'decoded':decoded,'logical_block':block})
        weights.append({'half_round':step,'controller_state_weights':[self.state_trace(x[0].to(self.device)) for x in states.values()]})
        if step % self.checkpoint_every == 0 or step == c.half_rounds:
            save_checkpoint(self,self.checkpoint_dir,self.identity,step,states,rows,weights,control_sum,max_action,instrument_nodes,max_states)
        if self.after_cycle:self.after_cycle(step,c.half_rounds)
    summary = self.summarize(rows)
    summary.update(control_mean_square=control_sum/c.half_rounds,control_max_abs=max_action,
        max_pseudomode_top1_population=max(r['pseudomode_top1_population'] for r in rows),
        max_pseudomode_top1_population_worst_logical_input=max(r['pseudomode_top1_population_worst_logical_input'] for r in rows))
    return {'config':asdict(c),'rows':rows,'summary':summary,'chois':chois,
        'encoding':self.encoding.metadata,'KL':self._cached_kl_audit,'policy':policy.metadata(),
        'evaluation':'exact_Born_joint_pseudomode_controller_state_aggregation',
        'branch_weights':weights,'no_qec_baseline':no_qec,'seed':int(seed),
        'numerical_diagnostics':self.numerical_metadata(),
        'environment':{'model_version':MODEL,'config_sha256':fingerprint(asdict(c)),
            'bath_retained_between_half_rounds':c.bath_reset=='never','bath_reset':c.bath_reset,
            'correlation_time':2/c.damping_rate,'correlation_time_is_measured':False,
            'nonmarkovianity_requires_independent_witness':True,
            'controller_can_observe_bath':False,'noise_fusion':False},
        'resource':{'max_controller_states_used':max_states,'instrument_nodes':instrument_nodes,
            'retained_record_window':mem,'retained_previous_action':recurrent},
        'aggregation_proof':'sum full unnormalized RCP states only when future controller states coincide',
        'sampling_error':'none; complete Born process; numerical propagation and truncation remain'}

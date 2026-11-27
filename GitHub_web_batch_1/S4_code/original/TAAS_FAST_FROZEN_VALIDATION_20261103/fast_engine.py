import observed_engine as m
from resume_loop import evaluate_resumable
from baseline_addons.fixed import FixedSBSPolicy

class CompactObserver:
    def __init__(self,config,samples=2,checkpoint_dir=None,identity=None,checkpoint_every=4,after_cycle=None):
        self.snapshots=[];self.checkpoint_dir=checkpoint_dir;self.identity=identity
        self.checkpoint_every=checkpoint_every;self.after_cycle=after_cycle
        super().__init__(config,samples,None)

    def _row(self,*args):
        result=super()._row(*args)
        snapshots,_,_=self.diagnostic_data()
        self.snapshots.extend(snapshots)
        # Completed half-round branches have been summed; discard their full distributions.
        self.observations.clear()
        return result

    def evaluate(self,policy=None,seed=0,store_choi=False,no_qec=False):
        if store_choi:raise ValueError('fast runner stores process metrics, not full decoded matrices')
        fixed=isinstance(self,m.CudaFixedEngine)
        if fixed and no_qec:raise ValueError('fixed sBs cannot be used as idle baseline')
        if fixed:policy=FixedSBSPolicy() if policy is None else policy
        self.torch.cuda.reset_peak_memory_stats(self.device)
        result=evaluate_resumable(self,policy,seed,False,no_qec)
        result['resource']['gpu_peak_allocated_bytes']=self.torch.cuda.max_memory_allocated(self.device)
        result['checkpoint_protocol']='full unnormalized RCP states, controller records, metrics and diagnostics; numeric-only ZIP'
        result['controlled_comparison']={'fixed_baseline':fixed,'no_test_reselection':True,'trained_feedback':not fixed and not no_qec}
        return result

class FastFixed(CompactObserver,m.ObservedFixed):pass
class FastCoordinate(CompactObserver,m.ObservedCoordinate):pass

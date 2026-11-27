"""Unconditional gate diagnostics, aggregated over ALL unnormalized controller branches."""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
os.environ.setdefault('TAAS_JOINT_BACKEND','cuda')
os.environ.setdefault('TAAS_GPU_RHS_BATCH','1')
import sys
from pathlib import Path
import numpy as np
ROOT=Path(os.environ.get('TAAS_RELEASE_ROOT',str(Path(__file__).resolve().parents[2]/'revisions/TAAS_QEC_FORMAL_GPU_TORCH280_CU128_20261030')))
sys.path.insert(0,str(ROOT))
from controlled_compare.gpu_engine import CudaFixedEngine,CudaCoordinateEngine
from nm_taas_s4.memory.engine import elapsed_time


class ObserveBranches:
    def __init__(self,config,samples=4,progress=None):
        if samples<1:raise ValueError('samples must be positive')
        self.samples=samples;self.progress=progress;self.observations={};self.rows_seen=[]
        self.step=0;self.clock=0.;self.gate_index=0;self.segment_index=0
        super().__init__(config)

    def observe(self,state,phase,clock=None):
        n,p=self.config.N,self.config.pseudomode_fock_dim
        anc=state.shape[0]//(2*n*p)
        x=state.reshape(2,anc,n,p,2,anc,n,p)
        c=2*self.torch.einsum('racpsacp->rsc',x).cpu().numpy().transpose(2,1,0)
        b=2*self.torch.einsum('racpsacp->rsp',x).cpu().numpy().transpose(2,1,0)
        key=(self.step,phase,round(self.clock if clock is None else clock,12))
        if key in self.observations:
            self.observations[key][0]+=c;self.observations[key][1]+=b
            self.observations[key][2]+=1
        else:self.observations[key]=[c,b,1,anc]

    def _row(self,joint,step,*args):
        self.step=step;self.clock=elapsed_time(step)
        self.observe(joint,'initial' if not step else 'post_half_round')
        result=super()._row(joint,step,*args)
        self.rows_seen.append(result[0])
        if self.progress:self.progress(step,self.config.half_rounds)
        return result

    def instrument(self,state,action,half_round):
        self.step=half_round;self.clock=elapsed_time(half_round-1)
        self.gate_index=0;self.segment_index=0
        return super().instrument(state,action,half_round)

    def apply_unitary(self,state,unitary):
        names=(['virtual_rotation'] if self.step>1 else [])+['ECD1_R1','ECD2_R2','ECD3_R3','final_R4_X']
        name=names[self.gate_index];self.gate_index+=1
        self.observe(state,'before_'+name)
        out=super().apply_unitary(state,unitary)
        self.observe(out,'after_'+name)
        return out

    def noise(self,state,duration):
        if self._is_no_qec:
            self.step+=1;self.clock=elapsed_time(self.step-1);self.segment_index=0
        self.segment_index+=1;label='noise'+str(self.segment_index)
        self.observe(state,label+'_start')
        for j in range(1,self.samples):
            probe=self.joint_noise.evolve(state,duration*j/self.samples)
            self.observe(probe,label+f'_fraction_{j}/{self.samples}',self.clock+duration*j/self.samples)
            del probe
        out=super().noise(state,duration)
        self.clock+=duration;self.observe(out,label+'_end')
        return out

    def diagnostic_data(self):
        rows=[];ce=[];be=[]
        worst=lambda x:float(np.linalg.eigvalsh((x+x.conj().T)/2)[-1])
        for (step,phase,clock),(c,b,count,anc) in self.observations.items():
            pop=np.trace(c,axis1=1,axis2=2).real/2
            total=c.sum(axis=0)
            rows.append({'half_round':step,'phase':phase,'time':clock,'branches_summed':count,
                'ancilla_dimension':anc,'top4_worst':worst(c[-4:].sum(axis=0)),
                'top8_worst':worst(c[-min(8,len(c)):].sum(axis=0)),
                'top1_worst':worst(c[-1]),'bath_top1_worst':worst(b[-1]),
                'trace_error':float(abs(pop.sum()-1)),
                'trace_preservation_error':float(np.linalg.norm(total-np.eye(2))),
                'mean_photon_number':float(np.arange(len(c))@pop),
                'minimum_photon_probability':float(pop.min()),
                'tails':{str(k):worst(c[k:].sum(axis=0)) for k in (16,32,64,96,128,160,192,256,320,384,512,640,768,1024) if k<len(c)}})
            ce.append(c);be.append(b)
        return rows,np.asarray(ce),np.asarray(be)


class ObservedFixed(ObserveBranches,CudaFixedEngine):pass
class ObservedCoordinate(ObserveBranches,CudaCoordinateEngine):pass

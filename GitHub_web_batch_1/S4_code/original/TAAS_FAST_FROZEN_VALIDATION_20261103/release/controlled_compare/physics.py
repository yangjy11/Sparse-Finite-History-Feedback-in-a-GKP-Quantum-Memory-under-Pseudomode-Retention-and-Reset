"""Explicit common-model routing for all four methods, including fixed sBs."""
from nm_taas_s4.lifetime.engine import LifetimeConfig
from nm_taas_s4.memory.pseudomode_channel import (
    NOISE, PseudomodeChannelConfig, PseudomodeCommonChannelEngine)
from baseline_addons.fixed import FixedSBSEngine, FixedSBSPolicy
from .model import CoordinateSBSEngine


class PseudomodeCoordinateEngine(PseudomodeCommonChannelEngine, CoordinateSBSEngine):
    def evaluate(self,policy,seed=0,store_choi=False,no_qec=False):
        self.memory_length(policy)
        result = super().evaluate(policy,seed,store_choi,no_qec)
        result['controlled_comparison'] = {'common_base':'standard_sbs_Sivak2023_TableS2_nominal',
            'trained_feedback':not no_qec,'fixed_baseline':False,'no_test_reselection':True}
        return result


class PseudomodeFixedEngine(PseudomodeCommonChannelEngine, FixedSBSEngine):
    def evaluate(self,policy=None,seed=0,store_choi=False,no_qec=False):
        if no_qec:
            raise ValueError('separate same-time idle reference required')
        policy = FixedSBSPolicy() if policy is None else policy
        self.memory_length(policy)
        result = super().evaluate(policy,seed,store_choi,False)
        result['standard_sbs_definition'] = {
            'source':'Sivak et al., Table S2; 10.1038/s41586-023-05782-6',
            'controls':'literal fixed standard sBs, no learned correction',
            'uses_project_reward':False,'optimized':False,
            'scope':'nominal sBs under the declared joint pseudomode environment',
            'selection':'none; fixed before training'}
        return result


def physics_config(settings):
    kind = settings.get('noise_model')
    if kind == NOISE:
        config = PseudomodeChannelConfig(**settings)
    elif kind in ('markov_loss_number_dephasing','none'):
        config = LifetimeConfig(**settings)
    else:
        raise ValueError('unsupported explicit environment: '+str(kind))
    config.validate()
    return config


def make_engine(settings, fixed=False):
    config = physics_config(settings) if isinstance(settings,dict) else settings
    if isinstance(config,PseudomodeChannelConfig):
        from nm_taas_s4.memory.gpu_runtime import cuda_enabled
        if cuda_enabled():
            from .gpu_engine import CudaFixedEngine, CudaCoordinateEngine
            return (CudaFixedEngine if fixed else CudaCoordinateEngine)(config)
        return (PseudomodeFixedEngine if fixed else PseudomodeCoordinateEngine)(config)
    return (FixedSBSEngine if fixed else CoordinateSBSEngine)(config)

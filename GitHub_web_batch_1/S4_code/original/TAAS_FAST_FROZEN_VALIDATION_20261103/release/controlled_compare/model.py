"""MF is exactly the shared subspace of the history policy, including startup."""
from dataclasses import dataclass
from functools import lru_cache
from typing import ClassVar
import numpy as np
from baseline_addons.engine import StandardSBSEngine
from nm_taas_s4.lifetime.engine import CalibratedEngine
from nm_taas_s4.lifetime.metrics import summarize_lifetime
from nm_taas_s4.memory.policy import validate_record
from nm_taas_s4.search.gqf_hardware_search_space import GQFHardwareSearchSpace
from . import PROTOCOL

FEATURE_NAMES = (('zero',) + tuple(f'bias_u{i}' for i in range(15))
    + tuple(f'latest_sign_u{i}' for i in range(15))
    + tuple(f'lag2_sign_u{i}' for i in range(15))
    + tuple(f'lag3_sign_u{i}' for i in range(15)))
METHOD_MAX_ID = {'taas_mf': 30, 'taas': 60}


@dataclass(frozen=True)
class CoordinatePolicy:
    architecture: tuple
    params: tuple
    max_action: float = .14
    feature_scale: float = .03
    target_independent: ClassVar[bool] = True

    def __post_init__(self):
        ids = tuple(self.architecture)
        if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
               or not 0 <= i <= 60 for i in ids):
            raise ValueError('coordinate feature IDs must be integers in [0,60]')
        weights = np.asarray(self.params, dtype=float)
        if weights.shape != (len(ids),) or not np.all(np.isfinite(weights)):
            raise ValueError('one finite coefficient per feature required')
        if not np.isfinite(self.max_action) or self.max_action <= 0:
            raise ValueError('positive finite action bound required')
        if not np.isfinite(self.feature_scale) or self.feature_scale <= 0:
            raise ValueError('positive finite common scale required')
        weights = weights.copy(); weights.setflags(write=False)
        object.__setattr__(self, 'architecture', ids)
        object.__setattr__(self, 'params', weights)

    def action(self, history, half_round):
        signs, _ = validate_record(history)
        # Shared startup: nominal circuit before any observed measurement.
        # Clock and previous actions are deliberately unused by both policies.
        action = np.zeros(15)
        if not len(signs):
            return action
        for feature, weight in zip(self.architecture, self.params):
            if feature == 0 or weight == 0:
                continue
            family, coordinate = divmod(feature-1, 15)
            value = 1. if family == 0 else (signs[-family] if len(signs) >= family else 0.)
            action[coordinate] += self.feature_scale*weight*value
        return np.clip(action, -self.max_action, self.max_action)

    def metadata(self):
        return {'protocol': PROTOCOL, 'policy_kind': 'nested_coordinate_feedback',
            'architecture': list(self.architecture), 'params': self.params.tolist(),
            'feature_names': [FEATURE_NAMES[i] for i in self.architecture],
            'max_action': self.max_action, 'feature_scale': self.feature_scale,
            'startup': 'all zero before first observed measurement, including bias',
            'unavailable_lag': 'zero', 'clock_used': False, 'past_actions_used': False,
            'execution_input': 'observed measurement signs only', 'oracle': False,
            'same_coordinate_basis_for_both_methods': True,
            'composition': 'sum selected coordinate terms, then clip once',
            'depth_semantics': 'feature term count, not quantum gate depth'}


class CoordinateSpace(GQFHardwareSearchSpace):
    def __init__(self, method, depth_range=(2,3,4), seed=0):
        if method not in METHOD_MAX_ID:
            raise ValueError('unknown controlled-comparison method')
        self.method = method
        super().__init__(depth_range=depth_range,
            allowed_blocks=tuple(range(METHOD_MAX_ID[method]+1)), seed=seed)

    def _validate(self):
        if not self.depth_range or any(d < 1 for d in self.depth_range):
            raise ValueError('positive feature counts required')
        if self.allowed_blocks != tuple(range(METHOD_MAX_ID[self.method]+1)):
            raise ValueError('complete declared nested dictionary required')
        if self.min_active_blocks < 0 or not 0 <= self.max_idle_fraction <= 1:
            raise ValueError('invalid structure repair settings')

    def readable(self, arch):
        return ' + '.join(FEATURE_NAMES[i] for i in arch.blocks)


class CoordinateSBSEngine(StandardSBSEngine):
    """Identical nominal sBs for both methods; permit their common corrections.

    Only the zero-only gate restriction is generalized. Preserve the existing
    displacement sign conversion and fourth ECD(0)=X for every correction.
    """
    @staticmethod
    def memory_length(policy):
        if not isinstance(policy, CoordinatePolicy):
            raise TypeError('controlled comparison requires CoordinatePolicy')
        active = [i for i, w in zip(policy.architecture, policy.params) if i and w != 0]
        # Even a bias needs one state bit to distinguish startup from later steps.
        return max((max(1, (i-1)//15) for i in active), default=0), False

    @lru_cache(maxsize=128)
    def _structured_gates(self, action_tuple):
        action = np.asarray(action_tuple, float)
        if action.shape != (15,) or not np.all(np.isfinite(action)):
            raise ValueError('finite 15-component action required')
        rq, ds, vr = CalibratedEngine._structured_gates(self, tuple(action))
        rq = list(rq)
        rq[3] = np.array([[0,1],[1,0]]) @ rq[3]
        return rq, [d[::-1].copy() for d in ds], vr

    @lru_cache(maxsize=128)
    def _unitaries(self, action_tuple):
        rq, ds, vr = self._structured_gates(action_tuple)
        n = self.config.N
        layers = [np.block([[r[1,0]*d[0],r[1,1]*d[0]],
                            [r[0,0]*d[1],r[0,1]*d[1]]]).astype(self.config.dtype)
                  for r,d in zip(rq[:3],ds)]
        return layers, np.kron(rq[3],np.eye(n)).astype(self.config.dtype), vr

    def summarize(self, rows):
        # Retain physical diagnostics without introducing the legacy LTS reward.
        return summarize_lifetime(rows, self.config.lifetime_threshold, self.config.tail_fraction)

    def evaluate(self, policy, seed=0, store_choi=False, no_qec=False):
        self.memory_length(policy)
        # Bypass StandardSBSEngine.evaluate's fixed-only attribution metadata.
        result = CalibratedEngine.evaluate(self, policy, seed, store_choi, no_qec)
        result['controlled_comparison'] = {'protocol': PROTOCOL,
            'common_base': 'standard_sbs_Sivak2023_TableS2_nominal',
            'trained_feedback': not no_qec, 'fixed_baseline': False,
            'no_test_reselection': True}
        return result

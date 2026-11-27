from nm_taas_s4.memory.pseudomode_cuda import CudaEngineMixin
from .physics import PseudomodeCoordinateEngine, PseudomodeFixedEngine


class CudaCoordinateEngine(CudaEngineMixin, PseudomodeCoordinateEngine):
    pass


class CudaFixedEngine(CudaEngineMixin, PseudomodeFixedEngine):
    def _unitaries(self, action_tuple):
        self._fixed_action(action_tuple)
        return super()._unitaries(action_tuple)

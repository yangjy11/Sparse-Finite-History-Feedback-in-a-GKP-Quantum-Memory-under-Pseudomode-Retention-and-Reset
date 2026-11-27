"""Small CUDA work buffers for every independent spectator block."""
from types import MethodType
import numpy as np
import fast_engine
import host_loop
import observed_engine
from controlled_compare.gpu_engine import CudaCoordinateEngine, CudaFixedEngine


def evolve(noise, state, duration):
    torch = noise.torch
    array_input = isinstance(state, np.ndarray)
    x = torch.as_tensor(state, dtype=torch.complex128, device=noise.device)
    dim = noise.dim
    if x.ndim != 2 or x.shape[0] != x.shape[1] or x.shape[0] % dim:
        raise ValueError('invalid joint state dimensions')
    if not np.isfinite(duration) or duration < 0:
        raise ValueError('invalid duration')
    k = x.shape[0] // dim
    blocks = x.reshape(k, dim, k, dim)
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    destination = out.view(k, dim, k, dim)
    shape = (1, noise.n, noise.m, noise.n, noise.m)
    for i in range(k):
        for j in range(k):
            block = blocks[i, :, j, :].contiguous().view(shape)
            if not torch.isfinite(block).all().item():
                raise ValueError('finite state required')
            evolved = noise._chunk(block, duration) if duration else block
            destination[i, :, j, :].copy_(evolved.reshape(dim,dim))
            del block, evolved
    return out.cpu().numpy() if array_input else out


class StreamKernels:
    def make_joint_noise(self, config):
        noise = super().make_joint_noise(config)
        noise.evolve = MethodType(evolve, noise)
        return noise

    def instrument(self, state, action, half_round):
        if len(self._gpu_gates) >= 4:
            self._gpu_gates.popitem(last=False)
        return super().instrument(state, action, half_round)

    def apply_unitary(self, state, unitary):
        # The gate acts only on d. Each (left spectator, right spectator,
        # left bath level, right bath level) has the same U B U† operation.
        u = self.torch.as_tensor(unitary, dtype=self.torch.complex128, device=self.device)
        m = self.config.pseudomode_fock_dim
        d = u.shape[0]
        k = state.shape[0] // (d*m)
        shape = (k, d, m, k, d, m)
        source = state.reshape(shape)
        out = self.torch.empty(state.shape, dtype=state.dtype, device=state.device)
        dest = out.view(shape)
        for left in range(k):
            for right in range(k):
                for bath in range(m):
                    # Batch over the right bath index, at most m matrices at once.
                    block = source[left,:,bath,right,:,:].permute(2,0,1).contiguous()
                    product = (u @ block) @ u.mH
                    dest[left,:,bath,right,:,:].copy_(product.permute(1,2,0))
                    del block, product
        return out

    def numerical_metadata(self):
        info=super().numerical_metadata()
        info.update(execution_profile='host_branches_streamed_cuda_v1', noise_blocks_per_chunk=1)
        return info


class StreamCoordinate(fast_engine.CompactObserver, observed_engine.ObserveBranches, StreamKernels, CudaCoordinateEngine):
    pass


class StreamFixed(fast_engine.CompactObserver, observed_engine.ObserveBranches, StreamKernels, CudaFixedEngine):
    pass


def install(runner):
    resident = fast_engine.evaluate_resumable
    def evaluate(engine, *args, **kwargs):
        implementation = host_loop.evaluate_resumable if isinstance(engine, StreamKernels) else resident
        return implementation(engine, *args, **kwargs)
    fast_engine.evaluate_resumable = evaluate
    def factory(original, streamed):
        def create(config, *args, **kwargs):
            engine = streamed if config.N * config.pseudomode_fock_dim >= 2560 else original
            return engine(config, *args, **kwargs)
        return create
    runner.FastCoordinate = factory(runner.FastCoordinate, StreamCoordinate)
    runner.FastFixed = factory(runner.FastFixed, StreamFixed)

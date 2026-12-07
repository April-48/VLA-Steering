"""Principal Steering Subspaces, paper equations (3)-(5).

The decoder accepts batched observations and flat initial noise, returning
normalized, clipped action chunks. Only forward queries are used; the basis
is estimated once and remains fixed during RL.
"""
import math

import torch


@torch.no_grad()
def estimate_basis(decoder, states, noises, delta=0.05, *, batch_size=1):
    """Return the response Gram, descending eigenvalues, and full eigenbasis.

    ``states`` has shape (N, ...), ``noises`` has shape (N, D), and decoder
    outputs have shape (batch, ...). D need not equal the decoded action size.
    ``batch_size`` counts probe states; each uses D+1 decoder evaluations.
    Results are CPU tensors (float64 Gram/spectrum, float32 basis).
    """
    if noises.ndim != 2 or min(noises.shape) == 0 or not noises.is_floating_point():
        raise ValueError('noises must be a nonempty floating-point (N, D) tensor')
    n, d = noises.shape
    if states.ndim < 1 or states.shape[0] != n or states.device != noises.device:
        raise ValueError('states and noises must share their batch size and device')
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError('delta must be positive and finite')
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    if not torch.isfinite(states).all() or not torch.isfinite(noises).all():
        raise ValueError('Probe states and noises must be finite')
    gram = torch.zeros(d, d, device=noises.device, dtype=torch.float64)
    offsets = torch.cat([noises.new_zeros(1, d), delta * torch.eye(
        d, device=noises.device, dtype=noises.dtype)])
    for start in range(0, n, batch_size):
        noise = noises[start:start + batch_size]
        count = len(noise)
        inputs = (noise[:, None, :] + offsets).reshape(-1, d)
        observations = states[start:start + count].repeat_interleave(d + 1, dim=0)
        outputs = decoder(observations, inputs)
        if outputs.ndim < 2 or outputs.shape[0] != count * (d + 1):
            raise ValueError('Decoder must return batched action vectors or chunks')
        if not torch.isfinite(outputs).all():
            raise ValueError('Decoder returned nonfinite probe actions')
        outputs = outputs.reshape(count, d + 1, -1)
        response = ((outputs[:, 1:] - outputs[:, :1]) / delta).double()
        gram += (response @ response.transpose(1, 2)).sum(0) / n
    if not torch.isfinite(gram).all() or gram.trace() <= 0:
        raise ValueError('Invalid or zero response Gram matrix')
    values, vectors = torch.linalg.eigh(gram)
    values, vectors = values.flip(0).clamp_min(0), vectors.flip(1)
    return gram.cpu(), values.cpu(), vectors.float().cpu()


def select_basis(basis, strategy='top', seed=1):
    """Order a full orthonormal basis for top/least/random subspace ablations.

    Random uses a seeded Haar orthogonal matrix, without advancing global RNGs.
    The unselected columns always form the corresponding Gaussian complement.
    """
    if basis.ndim != 2 or basis.shape[0] != basis.shape[1] or basis.shape[0] == 0:
        raise ValueError('basis must be a nonempty square matrix')
    if not basis.is_floating_point() or not torch.isfinite(basis).all():
        raise ValueError('basis must be finite and floating-point')
    identity = torch.eye(len(basis), device=basis.device, dtype=basis.dtype)
    if not torch.allclose(basis.T @ basis, identity, atol=1e-5, rtol=1e-5):
        raise ValueError('basis columns must be orthonormal')
    if strategy == 'top':
        return basis
    if strategy == 'least':
        return basis.flip(1)
    if strategy == 'random':
        rng = torch.Generator(device='cpu').manual_seed(seed)
        q, r = torch.linalg.qr(torch.randn(len(basis), len(basis), generator=rng))
        signs = torch.where(r.diag() < 0, -1., 1.)
        return (q * signs).to(device=basis.device, dtype=basis.dtype)
    raise ValueError(f'Unknown basis strategy: {strategy}')


def reconstruct(control, basis, complement):
    """Reconstruct w = V_k z + V_perp epsilon for arbitrary leading batch axes.

    Complement sampling belongs to the environment, outside actor/critic/replay.
    No clipping is applied to reconstructed noise: it would change z coordinates.
    """
    if control.ndim < 1 or basis.ndim != 2 or basis.shape[0] != basis.shape[1]:
        raise ValueError('control needs a final coordinate axis; basis must be square')
    k = control.shape[-1]
    if k > basis.shape[0] or complement.shape != (*control.shape[:-1], basis.shape[0]-k):
        raise ValueError('Control and complement dimensions must partition the basis')
    return control @ basis[:, :k].T + complement @ basis[:, k:].T

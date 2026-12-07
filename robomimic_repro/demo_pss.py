"""CPU-only PSS example with a synthetic frozen decoder; no simulation/assets."""
import argparse
import json

import torch

from pss import estimate_basis, reconstruct, select_basis


class ToyDecoder(torch.nn.Module):
    """A clipped action-chunk decoder with eight dominant noise directions."""

    def __init__(self, seed):
        super().__init__()
        # Separate seeds keep a random ablation independent of this toy decoder.
        rng = torch.Generator(device='cpu').manual_seed(seed)
        rotation = torch.linalg.qr(torch.randn(28, 28, generator=rng)).Q
        response = torch.tensor([0.3] * 8 + [0.015] * 20)
        self.register_buffer('weight', rotation * response)

    def forward(self, states, noise):
        actions = noise @ self.weight + 0.02 * states[:, :1]
        return actions.clamp(-1, 1).reshape(-1, 4, 7)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pss-dim', type=int, default=8)
    parser.add_argument('--basis', choices=['top', 'random', 'least'], default='top')
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.pss_dim <= 28:
        parser.error('--pss-dim must be between 1 and 28')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    decoder = ToyDecoder(seed=args.seed + 10000).eval().requires_grad_(False)
    states, noises = torch.randn(64, 19), torch.randn(64, 28)
    gram, values, eigenbasis = estimate_basis(decoder, states, noises, batch_size=8)
    basis = select_basis(eigenbasis, args.basis, args.seed)
    k = args.pss_dim
    control = torch.randn(4, k)
    complement = torch.randn(4, 28-k)
    noise = reconstruct(control, basis, complement)
    with torch.no_grad():
        actions = decoder(states[:4], noise)
    energy = (basis[:, :k].double().T @ gram @ basis[:, :k].double()).trace() / values.sum()
    print(json.dumps(dict(
        purpose='Synthetic mathematical smoke test; no RL performance claim',
        probe_states=64, delta=0.05, latent_dim=28, control_dim=k, basis=args.basis,
        response_energy=float(energy), isotropic_reference=k/28,
        max_control_reconstruction_error=float((noise @ basis[:, :k] - control).abs().max()),
        decoded_action_shape=list(actions.shape),
        decoder_has_gradients=any(p.grad is not None for p in decoder.parameters()),
    ), indent=2))


if __name__ == '__main__':
    main()

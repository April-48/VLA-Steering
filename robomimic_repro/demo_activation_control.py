"""CPU end-to-end mathematical demo; not a VLA or MuJoCo experiment."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from activation_control import (ActivationIntervention, Candidate, candidate_set,
                                controllability_options, dare_policy, fit_model,
                                select_by_rollout)
from pss import estimate_basis


class FrozenPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = torch.nn.Linear(4, 4, bias=False, dtype=torch.float64)
        self.output = torch.nn.Linear(4, 2, bias=False, dtype=torch.float64)
        with torch.no_grad():
            self.hidden.weight.copy_(-0.1*torch.eye(4))
            self.output.weight.copy_(torch.tensor([[0.7, 0., 0.02, 0.], [0., 0.4, 0., 0.01]]))
        self.eval().requires_grad_(False)

    def forward(self, state):
        return self.output(self.hidden(state))


class ToySimulator:
    """A linear plant driven by a frozen policy with hidden-layer intervention."""
    def __init__(self, policy, intervention, seed=1, process_std=0.001):
        self.policy, self.intervention = policy, intervention
        self.A = np.diag([1.03, 1.02, 0.92, 0.85])
        self.B = np.array([[0.15, 0.], [0., 0.12], [0.04, 0.], [0., 0.03]])
        self.rng = np.random.default_rng(seed)
        self.x = np.array([0.7, -0.5, 0.3, -0.2])
        self.time, self.process_std = 0, process_std

    def state(self):
        return self.x.copy()

    def snapshot(self):
        return self.x.copy(), self.time, deepcopy(self.rng.bit_generator.state)

    def restore(self, snapshot):
        self.x, self.time, rng = deepcopy(snapshot)
        self.rng.bit_generator.state = rng

    def step(self, control):
        with torch.no_grad(), self.intervention.apply(control):
            action = self.policy(torch.as_tensor(self.x[None])).numpy()[0]
        self.x = self.A @ self.x + self.B @ action + self.process_std*self.rng.normal(size=4)
        self.time += 1
        reward = -float(self.x @ self.x + 0.02*np.asarray(control) @ np.asarray(control))
        return self.state(), reward, False, {}


def run(seed=1, steps=30, output=None):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    policy = FrozenPolicy()
    original = {key: value.clone() for key, value in policy.state_dict().items()}
    rng = np.random.default_rng(seed)
    states = torch.as_tensor(rng.normal(size=(16, 4)))
    full_hook = ActivationIntervention(policy.hidden, torch.eye(4, dtype=torch.float64))

    def probe(state, control):
        with full_hook.apply(control):
            return policy(state)

    _, spectrum, basis = estimate_basis(probe, states, torch.zeros(16, 4, dtype=torch.float64),
                                        delta=0.01, batch_size=4)
    intervention = ActivationIntervention(policy.hidden, basis[:, :2].double())
    simulator = ToySimulator(policy, intervention, seed, process_std=0)
    x, u, y = [], [], []
    for _ in range(160):
        simulator.x = rng.normal(size=4)
        control = rng.uniform(-1, 1, size=2)
        x.append(simulator.state())
        u.append(control)
        y.append(simulator.step(control)[0])
    x, u, y = np.asarray(x), np.asarray(u), np.asarray(y)
    model, identification = fit_model(x[:128], u[:128], y[:128], ridge=0)
    identification['heldout_rmse'] = float(np.sqrt(np.mean((model.predict(x[128:], u[128:])-y[128:])**2)))
    horizon = 5
    matrix, values, options = controllability_options(model, horizon, count=2)
    lqr, diagnostics = dare_policy(model, np.zeros(4), bound=1., R=0.02*np.eye(2))
    candidates = candidate_set(model, lqr, horizon, count=2, scale=1.)
    methods = {}
    for method in ('baseline', 'lqr', 'combined'):
        env = ToySimulator(policy, intervention, seed+100)
        initial = env.state()
        trajectory, decisions, total = [initial.tolist()], [], 0.
        for _ in range(steps):
            if method == 'combined':
                control, record = select_by_rollout(env, candidates, horizon)
                decisions.append(record)
            elif method == 'lqr':
                control = lqr.action(0, env.state())
            else:
                control = np.zeros(2)
            state, reward, _, _ = env.step(control)
            trajectory.append(state.tolist())
            total += reward
        methods[method] = dict(return_value=total, initial_error=float(np.linalg.norm(initial)),
                               final_error=float(np.linalg.norm(env.state())),
                               trajectory=trajectory, decisions=decisions)
    frozen = all(torch.equal(original[key], value) for key, value in policy.state_dict().items())
    report = dict(purpose='Synthetic activation-control pipeline validation; not robot/VLA performance',
                  seed=seed, steps=steps, state_dim=4, hidden_width=4, control_dim=2,
                  pss_response_eigenvalues=spectrum.tolist(), identification=identification,
                  lqr=diagnostics, controllability_matrix_shape=list(matrix.shape),
                  control_sequence_shape=list(options.shape), controllability_eigenvalues=values.tolist(),
                  decoder_unchanged=frozen, methods=methods)
    if output:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        np.savez(output/'model.npz', A=model.A, B=model.B, c=model.c)
        (output/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--steps', type=int, default=30)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent/'results/activation_control_demo')
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    report = run(args.seed, args.steps, args.output)
    compact = {key: value for key, value in report.items() if key != 'methods'}
    compact['methods'] = {name: {k: v for k, v in result.items() if k not in ('trajectory', 'decisions')}
                          for name, result in report['methods'].items()}
    compact['output'] = str(args.output.resolve())
    print(json.dumps(compact, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

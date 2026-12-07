"""Small real RoboMimic activation-control check, separate from PSS/SAC training.

This uses observable normalized state as xi, a frozen DDIM policy and an explicit
hidden-layer additive actuator. It does not implement a language-conditioned VLA.
Branching replays the complete physical action prefix from the same reset seed,
including controller history, rather than restoring only MuJoCo qpos/qvel.
"""
import argparse
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from activation_control import (ActivationIntervention, candidate_set, dare_policy,
                                finite_horizon_policy, fit_model, select_by_rollout)
from pss import estimate_basis


class ReplaySimulator:
    """Slower but auditable branching without private controller serialization."""

    def __init__(self, physical_env, decode, seed):
        self.env, self.decode, self.seed = physical_env, decode, seed
        self.x, _ = self.env.reset(seed=seed)
        self.history = []
        self.done = False

    def state(self):
        return self.x.copy()

    def snapshot(self):
        return dict(state=self.state(), history=deepcopy(self.history), done=self.done,
                    physics=np.asarray(self.env.sim.get_state()['states']).copy())

    def restore(self, snapshot):
        self.x, _ = self.env.reset(seed=self.seed)
        for action in snapshot['history']:
            self.x, _, done, truncated, _ = self.env.step(action.copy())
        self.history = deepcopy(snapshot['history'])
        self.done = snapshot['done']
        np.testing.assert_allclose(self.x, snapshot['state'], atol=1e-6, rtol=0,
                                   err_msg='Replay did not restore the same observation')
        np.testing.assert_allclose(self.env.sim.get_state()['states'], snapshot['physics'],
                                   atol=1e-8, rtol=0, err_msg='Replay did not restore the same physics')

    def step(self, control):
        if self.done:
            raise RuntimeError('Cannot step a finished rollout')
        action = np.asarray(self.decode(self.x, control), dtype=np.float32).reshape(28)
        self.x, reward, done, truncated, info = self.env.step(action)
        self.history.append(action.copy())
        self.done = done or truncated
        return self.state(), reward, self.done, info


def preflight(args):
    from runtime import ROOT
    modules = ('hydra', 'gymnasium', 'imageio', 'robomimic', 'robosuite', 'stable_baselines3')
    missing = [name for name in modules if importlib.util.find_spec(name) is None]
    paths = [ROOT/f'assets/{args.task}/{name}' for name in ('diffusion.pt', 'normalization.npz')]
    absent = [str(path) for path in paths if not path.is_file()]
    cuda = not args.device.startswith('cuda') or torch.cuda.is_available()
    return dict(ready=not missing and not absent and cuda, missing_modules=missing,
                missing_assets=absent, requested_device=args.device, device_available=cuda)


def run(args):
    # Keep these imports lazy: --help / --preflight work without MuJoCo packages.
    from environments import ChunkEnv
    from policies import Generator
    from runtime import ROOT, atomic_json, sha256

    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    decoder = Generator(args.task, 'diffusion', args.device)
    original = {key: value.detach().cpu().clone() for key, value in decoder.model.state_dict().items()}
    env = None
    report = dict(purpose='Short real robot-simulation execution check; not a VLA or performance claim',
                  status='started', task=args.task, seed=args.seed, xi='normalized observed RoboMimic state',
                  intervention_layer=args.layer, intervention_calls='every denoising invocation',
                  noise='fixed zero initial diffusion noise for every query',
                  branching='full seeded physical-action-prefix replay; observation and physics checked',
                  controller=args.lqr, checkpoint_sha256=sha256(decoder.checkpoint),
                  normalization_sha256=sha256(ROOT/f'assets/{args.task}/normalization.npz'),
                  source_sha256={name: sha256(Path(__file__).resolve().parent/name) for name in
                                 ('activation_control.py', 'activation_smoke.py', 'pss.py', 'policies.py', 'environments.py')},
                  settings={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()})
    atomic_json(output/'summary.json', report)
    rng = np.random.default_rng(args.seed)
    noise = torch.zeros(1, 28, device=args.device)

    def unmodified(state):
        return decoder(np.asarray(state)[None], noise).cpu().numpy().reshape(28)

    try:
        env = ChunkEnv(args.task)
        # Independent episode seeds supply representative activation probes.
        probe_states = []
        for episode in range(2):
            state, _ = env.reset(seed=args.seed+1000+episode)
            for _ in range(8):
                probe_states.append(state.copy())
                state, _, _, _, _ = env.step(unmodified(state))
        layer = decoder.model.get_submodule(args.layer)
        shapes = []

        def capture(module, inputs, value):
            if not isinstance(value, torch.Tensor) or value.ndim != 2:
                raise ValueError('This smoke adapter requires a (batch, hidden_width) layer output')
            shapes.append(tuple(value.shape))

        handle = layer.register_forward_hook(capture)
        try:
            unmodified(probe_states[0])
        finally:
            handle.remove()
        if not shapes or len({shape[-1] for shape in shapes}) != 1:
            raise ValueError('Selected hidden layer did not produce a consistent feature width')
        hidden = shapes[0][-1]
        if not args.control_dim <= args.probe_dim <= hidden:
            raise ValueError('Need control_dim <= probe_dim <= hidden layer width')
        random = torch.randn(hidden, args.probe_dim, generator=torch.Generator().manual_seed(args.seed))
        candidate_basis = torch.linalg.qr(random, mode='reduced').Q.to(args.device)
        hook = ActivationIntervention(layer, candidate_basis)

        def probe(states, coordinates):
            with hook.apply(coordinates):
                return decoder(states, noise.expand(len(states), -1))

        states = torch.as_tensor(np.asarray(probe_states), device=args.device)
        gram, values, vectors = estimate_basis(probe, states,
            torch.zeros(len(states), args.probe_dim, device=args.device), delta=args.delta, batch_size=2)
        basis = candidate_basis @ vectors[:, :args.control_dim].to(args.device)
        hook = ActivationIntervention(layer, basis)

        def decode(state, control):
            with torch.no_grad(), hook.apply(control):
                return decoder(np.asarray(state)[None], noise).cpu().numpy().reshape(28)

        test_control = np.full(args.control_dim, args.bound/2)
        np.testing.assert_array_equal(decode(probe_states[0], test_control),
                                      decode(probe_states[0], test_control),
                                      err_msg='Policy query must be deterministic for fixed state/control')
        report['fixed_query_deterministic'] = True

        # One-step affine approximation fitted in a small bounded actuator region.
        # Last two episode seeds are held out; no random transition-level leakage.
        xs, us, ys, groups = [], [], [], []
        episodes = 8
        for episode in range(episodes):
            state, _ = env.reset(seed=args.seed+2000+episode)
            for _ in range(args.probe_steps):
                control = rng.uniform(-args.bound, args.bound, args.control_dim)
                nxt, _, _, _, _ = env.step(decode(state, control))
                xs.append(state.copy())
                us.append(control)
                ys.append(nxt.copy())
                groups.append(episode)
                state = nxt
        x, u, y, groups = np.asarray(xs), np.asarray(us), np.asarray(ys), np.asarray(groups)
        train = groups < episodes-2
        model, identification = fit_model(x[train], u[train], y[train], ridge=args.ridge)
        heldout = float(np.sqrt(np.mean((model.predict(x[~train], u[~train])-y[~train])**2)))
        identity_rmse = float(np.sqrt(np.mean((x[~train]-y[~train])**2)))
        identification.update(heldout_rmse=heldout, heldout_samples=int((~train).sum()),
            identity_prediction_rmse=identity_rmse,
            max_allowed_heldout_rmse=args.max_model_rmse)
        report.update(identification=identification, hidden_width=hidden,
                      pss_response_eigenvalues=values.tolist(),
                      pss_probe_space='seeded random orthonormal hidden subspace, not the full hidden layer')
        np.savez(output/'model_and_probes.npz', A=model.A, B=model.B, c=model.c,
                 states=x, controls=u, next_states=y, train_mask=train, basis=basis.cpu().numpy(),
                 response_gram=gram.numpy())
        atomic_json(output/'summary.json', report)
        if heldout > args.max_model_rmse:
            raise ValueError('Held-out state prediction error exceeds the configured threshold')
        if heldout > identity_rmse + 1e-8:
            raise ValueError('Held-out model prediction is worse than the no-motion baseline')
        if np.linalg.norm(model.B) < 1e-9:
            raise ValueError('No measurable intervention-to-state response in the fitted B matrix')

        if args.target_json:
            target = np.asarray(json.loads(args.target_json.read_text()), dtype=float)
            target_source = str(args.target_json.resolve())
        else:
            # A deliberately modest engineering target, not a task success state.
            target, _ = env.reset(seed=args.seed+3000)
            for _ in range(args.decisions):
                target, _, _, _, _ = env.step(unmodified(target))
            target_source = 'unmodified policy reference state on a separate seed; NOT a task goal'
        if target.shape != model.c.shape or not np.isfinite(target).all():
            raise ValueError('Target JSON must contain a finite normalized observation vector')
        report.update(target=target.tolist(), target_source=target_source)
        if args.lqr == 'dare':
            lqr, report['lqr_diagnostics'] = dare_policy(model, target, args.bound,
                                                       R=args.control_cost*np.eye(args.control_dim))
        else:
            lqr = finite_horizon_policy(model, target, args.horizon, args.bound,
                                        R=args.control_cost*np.eye(args.control_dim))
        candidates = candidate_set(model, lqr, args.horizon, args.options, args.option_scale)
        methods = {}
        for method in ('baseline', 'lqr', 'combined'):
            trials = []
            for episode in range(args.episodes):
                simulator = ReplaySimulator(env, decode, args.seed+4000+episode)
                total, trace, info = 0., [], {}
                for decision in range(args.decisions):
                    record = dict(decision=decision)
                    if method == 'combined':
                        control, selection = select_by_rollout(simulator, candidates, args.horizon)
                        record['selection'] = selection
                    elif method == 'lqr':
                        control = lqr.action(0, simulator.state())
                    else:
                        control = np.zeros(args.control_dim)
                    state, reward, done, info = simulator.step(control)
                    total += reward
                    record.update(control=control.tolist(), reward=reward, state=state.tolist())
                    trace.append(record)
                    if done:
                        break
                trials.append(dict(seed=simulator.seed, return_value=total,
                    executed_low_level_steps=env.count, is_success=bool(info.get('is_success', False)),
                    terminal_target_error=float(np.linalg.norm(simulator.state()-target)), trace=trace))
            methods[method] = trials
            report['methods'] = methods
            atomic_json(output/'summary.json', report)
        report['decoder_unchanged'] = all(torch.equal(original[key], value.cpu())
                                          for key, value in decoder.model.state_dict().items())
        if not report['decoder_unchanged']:
            raise RuntimeError('Frozen decoder parameters or buffers changed')
        report['status'] = 'execution_check_completed'
    except Exception as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        atomic_json(output/'summary.json', report)
        if env is not None:
            env.close()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['lift', 'can', 'square'], default='lift')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--layer', default='network.mlp_mean.layers.1')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--probe-dim', type=int, default=16)
    parser.add_argument('--control-dim', type=int, default=4)
    parser.add_argument('--probe-steps', type=int, default=8)
    parser.add_argument('--delta', type=float, default=0.05)
    parser.add_argument('--bound', type=float, default=0.15)
    parser.add_argument('--ridge', type=float, default=1e-4)
    parser.add_argument('--max-model-rmse', type=float, default=0.25)
    parser.add_argument('--lqr', choices=['finite', 'dare'], default='finite')
    parser.add_argument('--control-cost', type=float, default=0.1)
    parser.add_argument('--horizon', type=int, default=2)
    parser.add_argument('--options', type=int, default=2)
    parser.add_argument('--option-scale', type=float, default=0.25)
    parser.add_argument('--decisions', type=int, default=3)
    parser.add_argument('--episodes', type=int, default=2)
    parser.add_argument('--target-json', type=Path)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent/'results/activation_smoke')
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if min(args.probe_dim, args.control_dim, args.probe_steps, args.horizon,
           args.options, args.decisions, args.episodes) < 1:
        parser.error('Dimensions and rollout counts must be positive')
    if args.control_dim > args.probe_dim or args.probe_steps > 75 or args.decisions > 75:
        parser.error('Need control_dim <= probe_dim and at most 75 chunks for this short check')
    if not all(np.isfinite(value) and value > 0 for value in
               (args.delta, args.bound, args.max_model_rmse, args.control_cost, args.option_scale)):
        parser.error('Probe delta, bound, error threshold, control cost and option scale must be positive')
    if not np.isfinite(args.ridge) or args.ridge < 0:
        parser.error('ridge must be finite and nonnegative')
    checks = preflight(args)
    if args.preflight or not checks['ready']:
        print(json.dumps(checks, indent=2))
        if not checks['ready']:
            raise SystemExit(1)
        return
    report = run(args)
    print(json.dumps(dict(status=report['status'], output=str(args.output.resolve())), indent=2))


if __name__ == '__main__':
    main()

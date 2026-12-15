"""Paired CPU comparison on the partner's point robot and frozen policies."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import steering
import torch

from steering.budget import CountedPolicy
from steering.configuration import Experiment, factory_for
from steering.dynamics import collect_observations, collect_transitions
from steering.experiment import fingerprint, manifest, run_episode
from steering.interfaces import bounded
from steering.metrics import jsonable, plot_summary, save_csv, summarize, write_json
from steering.research_planner import ResearchConfig
from steering.subspace import Subspace

import activation_control
import joint_control
import pss
from activation_control import Candidate, fit_model, select_by_rollout
from joint_control import adaptive_basis, tracking_candidates
from pss import estimate_basis


class BranchAdapter:
    """Translate a control in the fitted basis into a physical simulator step."""
    def __init__(self, episode, policy, sub):
        self.ep, self.policy, self.sub = episode, policy, sub

    def snapshot(self):
        return self.ep.sim.snapshot()

    def restore(self, root):
        self.ep.sim.restore(root)

    def state(self):
        return self.ep.encode(self.ep.sim.observe())

    def step(self, control):
        delta = self.sub.lift(control)
        action = self.policy.action(self.ep.sim.observe(), self.ep.prompt, delta)
        step = self.ep.sim.step(action)
        return self.ep.encode(step.observation), step.reward, step.done, dict(
            action=action, success=self.ep.success(step), delta_norm=np.linalg.norm(delta))


def fixed_basis(policy, obs, prompt, cfg, diag):
    """April's full-coordinate forward Gram, with numerical null modes removed."""
    def decode(ids, controls):
        out = [policy.action(obs[i], prompt, u.numpy()) for i, u in zip(ids.tolist(), controls)]
        return torch.from_numpy(np.stack(out))

    start = policy.calls
    _, eig, vectors = estimate_basis(
        decode, torch.arange(len(obs)), torch.zeros(len(obs), policy.activation_dim, dtype=torch.float64),
        delta=cfg.probe_epsilon)
    rank = min(cfg.subspace_rank, int((eig > eig[0] * 1e-12).sum()))
    energy = float(eig[:rank].sum() / eig.sum())
    diag.update(probe_difference='forward', effective_rank=rank, retained_energy=energy,
                probe_epsilon=cfg.probe_epsilon, probe_queries=policy.calls-start)
    return Subspace(vectors[:, :rank].double().numpy(), eig[:rank].sqrt().numpy(),
                    energy, policy.calls-start)


def refit(ep, policy, cfg, rng, method, seed):
    diag = {}
    obs = collect_observations(ep.sim, policy, ep.prompt, cfg.probe_observations)
    if method == 'fixed':
        sub = fixed_basis(policy, obs, ep.prompt, cfg, diag)
    else:
        sub = adaptive_basis(policy, obs, ep.prompt, rank=cfg.subspace_rank, seed=seed,
                             epsilons=np.multiply(cfg.probe_epsilon, cfg.epsilon_multipliers),
                             report=diag)

    def sample(branches):
        return collect_transitions(ep.sim, policy, ep.prompt, ep.encode, sub, branches=branches,
                                   steps=cfg.identification_steps, radius=cfg.radius, rng=rng)

    model, fit = fit_model(*sample(cfg.train_branches), ridge=cfg.ridge)
    x, u, y = sample(cfg.validation_branches)
    rmse = float(np.sqrt(np.mean((model.predict(x, u) - y)**2)))
    Q = np.diag(cfg.q_weights)
    R = np.eye(model.B.shape[1]) * cfg.r
    options, riccati = tracking_candidates(
        model, ep.target, Q, R, cfg.radius, cfg.horizon, cfg.option_rank, scale=1.)
    # Match the partner's Euclidean radius, including during candidate rollouts.
    candidates = [Candidate(c.name, lambda t, x, c=c: bounded(c.policy(t, x), cfg.radius),
                            cfg.radius) for c in options]
    diag.update(fit=fit, validation_rmse=rmse, lqr=riccati,
                equilibrium_exceeds_radius=np.linalg.norm(riccati['equilibrium']) > cfg.radius)
    return BranchAdapter(ep, policy, sub), candidates, diag


def control_episode(ep, cfg, method, seed, steps, trace):
    """Shared simulation and planner for the fixed and adaptive probe arms."""
    policy = CountedPolicy(ep.policy)
    before, kind = fingerprint(ep.policy)
    rng = np.random.default_rng(seed)
    start = perf_counter()
    total = planning = 0.
    selections = {}
    with trace.open('w', encoding='utf-8') as stream:
        for t in range(steps):
            t0, calls = perf_counter(), policy.calls
            policy.limit = calls + cfg.query_budget if cfg.query_budget else None
            diag = {}
            try:
                if t % cfg.refit_interval == 0:
                    env, candidates, diag = refit(ep, policy, cfg, rng, method, seed)
                u, record = select_by_rollout(env, candidates, cfg.horizon, cfg.discount)
            finally:
                policy.limit = None
            elapsed = perf_counter() - t0
            planning += elapsed
            state, reward, done, info = env.step(u)
            total += reward
            distance = float(np.linalg.norm(state - ep.target))
            winner = record['winner']
            selections[winner] = selections.get(winner, 0) + 1
            row = dict(step=t, state=state, distance=distance, reward=reward, return_so_far=total,
                       done=done, selected=winner, candidates=record['candidates'], first_control=u,
                       planning_queries=policy.calls-calls-1, policy_queries_so_far=policy.calls,
                       planning_seconds=elapsed, **info, **diag)
            stream.write(json.dumps(jsonable(row), allow_nan=False) + '\n')
            if done or info['success']:
                break
    if fingerprint(ep.policy)[0] != before:
        raise RuntimeError('Frozen policy changed during evaluation')
    return {'status': 'ok', 'return': total, 'steps': t+1, 'success': bool(info['success']),
            'final_distance': distance, 'policy_queries': policy.calls, 'planning_seconds': planning,
            'elapsed_seconds': perf_counter()-start, 'fallback_steps': 0,
            'parameter_fingerprint_unchanged': True, 'fingerprint_kind': kind,
            'selected_counts': json.dumps(selections, sort_keys=True)}


def run(out, *, checkpoint=None, seeds=(7, 19, 31), initial_ids=(0,), steps=25):
    backend = dict(name='toy', noise=.01)
    if checkpoint is not None:
        backend.update(name='mini', checkpoint=str(checkpoint))
    planner = ResearchConfig(
        probes=32 if checkpoint else 12, subspace_rank=2, probe_observations=3,
        train_branches=10, validation_branches=3, identification_steps=6,
        horizon=5, option_rank=2, amplitudes=(.5, 1.), q_weights=(5, 5, .5, .5),
        refit_interval=4, query_budget=1000, strict=True)
    cfg = Experiment(backend, planner, tasks=('green', 'blue'), seeds=seeds, steps=steps,
                     initial_ids=initial_ids, methods=('baseline', 'lqr', 'combined'))
    factory = factory_for(backend)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out/'traces').mkdir()
    methods = (*cfg.methods, 'fixed', 'joint')
    files = [Path(__file__), Path(activation_control.__file__), Path(joint_control.__file__),
             Path(pss.__file__), *sorted(Path(steering.__file__).parent.rglob('*.py'))]
    hashes = {f.parent.name + '/' + f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    write_json(out/'manifest.json', {**manifest(cfg), 'paired_methods': methods,
                                    'option_scale': 1., 'source_sha256': hashes})
    rows = []
    for task, seed, initial, method in product(cfg.tasks, cfg.seeds, cfg.initial_ids, methods):
        trace = f'traces/{task}-{seed}-{initial}-{method}.jsonl'
        row = dict(task=task, seed=seed, initial_id=initial, method=method, trace=trace)
        ep = None
        try:
            ep = factory.episode(task, seed, initial)
            row['initial_state'] = json.dumps(jsonable(ep.encode(ep.sim.observe())))
            evaluate = run_episode if method in cfg.methods else control_episode
            row.update(evaluate(ep, planner, method, seed, steps, out/trace))
        except Exception as exc:
            row.update(status='error', error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            if ep is not None:
                ep.close()
            rows.append(row)
            save_csv(out/'episodes.csv', rows)
            write_json(out/'summary.json', summarize(rows))
    summary = summarize(rows)
    plot_summary(summary, out)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--checkpoint', type=Path, help='Frozen mini checkpoint, otherwise use toy')
    parser.add_argument('--seeds', nargs='+', type=int, default=[7, 19, 31])
    parser.add_argument('--initial-ids', nargs='+', type=int, default=[0])
    parser.add_argument('--steps', type=int, default=25)
    args = parser.parse_args()
    print(json.dumps(run(args.output, checkpoint=args.checkpoint, seeds=args.seeds,
                         initial_ids=args.initial_ids, steps=args.steps), indent=2))

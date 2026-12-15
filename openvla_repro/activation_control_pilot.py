"""Bounded OpenVLA/LIBERO pilot for the user's activation + PSS + LQR sketch.

Uses the existing pinned model/preprocessing. This is a new hybrid experiment,
not a reproduction of CTRL-STEER's PPO training or reported success rates.
"""
import argparse
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

import activation_control as control_core
import activation_steering as steering_adapter
import joint_control
import pss as pss_core
from activation_control import fit_model, select_by_rollout
from activation_steering import (CLUSTER_SOURCE, UP_CLUSTER, FFNCoefficientIntervention,
                                 HeightPID, audit_neurons)
from pss import estimate_basis


def save_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def verify_frozen(model, versions, report):
    unchanged = versions == [parameter._version for parameter in model.parameters()]
    frozen = all(not p.requires_grad and p.grad is None for p in model.parameters())
    report.update(parameter_versions_unchanged=unchanged, parameters_frozen_without_gradients=frozen)
    if not unchanged or not frozen:
        raise RuntimeError('Frozen VLA parameter checks failed')


class VLAQueries:
    def __init__(self, cfg, model, processor, description, indices, budget):
        from experiments.robot.openvla_utils import get_vla_action
        from experiments.robot.libero.libero_utils import get_libero_image
        from experiments.robot.robot_utils import normalize_gripper_action, invert_gripper_action
        self.cfg, self.model, self.processor, self.description = cfg, model, processor, description
        self.get_action, self.get_image = get_vla_action, get_libero_image
        self.normalize_gripper, self.invert_gripper = normalize_gripper_action, invert_gripper_action
        self.full_hook = FFNCoefficientIntervention(model, indices)
        self.pss_hook, self.count, self.seconds, self.budget = None, 0, 0., budget

    @torch.no_grad()
    def query(self, observation, control=None, mode='add', full=False):
        if self.count >= self.budget:
            raise RuntimeError(f'VLA query budget exhausted: {self.budget}')
        image = self.get_image(observation, 224)
        hook = self.full_hook if full else self.pss_hook
        context = nullcontext() if control is None else hook.apply(control, mode)
        start = time.monotonic()
        with context:
            raw = self.get_action(self.model, self.processor, self.cfg.pretrained_checkpoint,
                {'full_image': image}, self.description, self.cfg.unnorm_key, center_crop=True)
        self.count += 1
        self.seconds += time.monotonic()-start
        raw = np.asarray(raw, dtype=float)
        if raw.shape != (7,) or not np.isfinite(raw).all():
            raise ValueError('VLA returned an invalid physical action')
        stats = self.model.get_action_stats(self.cfg.unnorm_key)
        low, high = np.asarray(stats['q01']), np.asarray(stats['q99'])
        mask = np.asarray(stats.get('mask', np.ones(7, dtype=bool)))
        denominator = np.where(mask, high-low, 1.)
        if np.any(denominator[mask] <= 0):
            raise ValueError('Invalid action normalization bounds')
        normalized = np.where(mask, 2*(raw-low)/denominator-1, raw).clip(-1, 1)
        physical = self.invert_gripper(self.normalize_gripper(raw.copy(), binarize=True))
        return physical, normalized


class LIBEROReplay:
    """Restore the seed, official init state, warm-up and all executed actions."""
    def __init__(self, env, queries, initial_state, seed, warmup=20, task_weight=100.):
        self.env, self.queries, self.initial_state = env, queries, initial_state
        self.seed, self.warmup, self.task_weight = seed, warmup, task_weight
        self.history = []
        self.reset()
        self.initial_height = float(self.state()[0])
        self.target = 2*self.initial_height

    def reset(self):
        self.env.seed(self.seed)
        self.env.reset()
        self.observation = self.env.set_init_state(self.initial_state)
        self.done = self.success = False
        for _ in range(self.warmup):
            self.observation, _, done, _ = self.env.step([0., 0., 0., 0., 0., 0., -1.])
            if done or self.env.check_success():
                raise RuntimeError('Task ended during warm-up')
        self.history = []

    def state(self):
        return np.asarray([self.observation['robot0_eef_pos'][2]], dtype=float)

    def snapshot(self):
        return dict(history=deepcopy(self.history), state=self.state(), done=self.done, success=self.success,
                    physics=self.env.get_sim_state().copy())

    def restore(self, snapshot):
        self.reset()
        for action in snapshot['history']:
            self.observation, _, _, _ = self.env.step(action.tolist())
        self.history = deepcopy(snapshot['history'])
        self.done, self.success = snapshot['done'], snapshot['success']
        np.testing.assert_allclose(self.state(), snapshot['state'], atol=1e-8, rtol=0,
                                   err_msg='Candidate replay changed concept state')
        np.testing.assert_allclose(self.env.get_sim_state(), snapshot['physics'], atol=1e-8, rtol=0,
                                   err_msg='Candidate replay changed simulator physics')

    def step(self, control, mode='add', full=False):
        if self.done:
            raise RuntimeError('Cannot step a completed task')
        physical, _ = self.queries.query(self.observation, control, mode, full)
        self.observation, task_reward, done, _ = self.env.step(physical.tolist())
        self.history.append(physical.copy())
        self.success = bool(self.env.check_success())
        self.done = bool(done or self.success)
        height = float(self.state()[0])
        # New hybrid objective, explicitly different from the paper's linear
        # height reward: quadratic concept error + sparse task success.
        steering_reward = -(height-self.target)**2
        reward = steering_reward + self.task_weight*float(self.success)
        return self.state(), reward, self.done, dict(height=height,
            task_reward=float(task_reward), success=self.success, steering_reward=steering_reward)


def probe_response(queries, probes, args, report):
    """Keep exact fixed-forward profiling available alongside adaptive SVD."""
    policy = joint_control.NormalizedFFNPolicy(queries)
    report['pss_measurement'] = 'normalized decoded 7D actions, before environment gripper conversion'
    if args.adaptive_probes:
        sub = joint_control.adaptive_basis(
            policy, probes, queries.description, rank=args.control_dim, seed=args.seed,
            epsilons=[args.delta * m for m in (1, 2, 4)], report=report)
        report['pss_probe_delta'] = report['probe_attempts'][-1]['epsilon']
        # A truncated SVD does not supply the complete Gram matrix.
        return sub.basis, dict(retained_singular_values=sub.singular_values)

    def decode(ids, controls):
        actions = [policy.action(probes[int(index)], queries.description, control.cpu().numpy())
                   for index, control in zip(ids[:, 0].tolist(), controls)]
        return torch.as_tensor(np.asarray(actions), dtype=torch.float64)

    report.update(probe_difference='forward', pss_probe_delta=args.delta)
    gram, eigenvalues, eigenbasis = estimate_basis(decode,
        torch.arange(len(probes))[:, None], torch.zeros(len(probes), policy.activation_dim, dtype=torch.float64),
        delta=args.delta, batch_size=1)
    report.update(pss_eigenvalues=eigenvalues.tolist(), requested_rank=args.control_dim)
    return eigenbasis[:, :args.control_dim].numpy(), dict(gram=gram.numpy(), eigenvalues=eigenvalues.numpy())


def run(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    report = dict(status='loading', purpose='OpenVLA hybrid execution pilot, not paper-level performance',
        activation_paper='https://arxiv.org/abs/2606.00269',
        pss_paper='https://arxiv.org/abs/2609.33765', seed=args.seed,
        suite=args.suite, task_id=args.task_id, selected_neuron_source=CLUSTER_SOURCE,
        selected_neurons=UP_CLUSTER, token_scope='all positions at each autoregressive invocation',
        combined_intervention='additive delta in selected FFN coefficients; not paper coefficient replacement',
        pid_intervention='coefficient replacement with shared PID alpha in [0,20]',
        xi='end-effector height in meters', target='twice initial end-effector height',
        reward='negative squared height error + task_weight * task success',
        settings={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        source_sha256={Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for path in (__file__, steering_adapter.__file__, control_core.__file__,
                         pss_core.__file__, joint_control.__file__)})
    save_json(output/'summary.json', report)
    env, model, queries = None, None, None
    try:
        if args.adaptive_probes:
            from steering import audit
            report['source_sha256']['steering/audit.py'] = hashlib.sha256(
                Path(audit.__file__).read_bytes()).hexdigest()
        if not args.probe_only:
            import imageio.v2 as imageio
        if not torch.cuda.is_available():
            raise RuntimeError('This bounded 7B pilot requires a GPU')
        import tensorflow as tf
        tf.config.set_visible_devices([], 'GPU')
        from libero.libero import benchmark
        from experiments.robot.openvla_utils import get_vla, get_processor
        from experiments.robot.libero.libero_utils import get_libero_env
        from experiments.robot.robot_utils import set_seed_everywhere
        torch.set_num_threads(4)
        set_seed_everywhere(args.seed)
        manifest = json.loads((args.work/'results/checkpoints.json').read_text())[args.suite]
        checkpoint = Path(manifest['path'])
        if not checkpoint.is_dir():
            raise FileNotFoundError(f'Pinned checkpoint is absent: {checkpoint}; no unpinned download')
        cfg = SimpleNamespace(pretrained_checkpoint=str(checkpoint), load_in_8bit=False,
                              load_in_4bit=False, unnorm_key=args.suite)
        model = get_vla(cfg).eval().requires_grad_(False)
        versions = [parameter._version for parameter in model.parameters()]
        if cfg.unnorm_key not in model.norm_stats:
            cfg.unnorm_key += '_no_noops'
        if cfg.unnorm_key not in model.norm_stats:
            raise ValueError('Checkpoint lacks the suite action normalization statistics')
        processor = get_processor(cfg)
        report.update(checkpoint=manifest, unnorm_key=cfg.unnorm_key,
            versions=dict(torch=torch.__version__, numpy=np.__version__, tensorflow=tf.__version__))
        report['status'] = 'auditing_neurons'
        save_json(output/'summary.json', report)
        audit = audit_neurons(model, processor.tokenizer, UP_CLUSTER)
        save_json(output/'neuron_audit.json', dict(source=CLUSTER_SOURCE, checkpoint=manifest, neurons=audit))
        suite = benchmark.get_benchmark_dict()[args.suite]()
        task = suite.get_task(args.task_id)
        initial_states = suite.get_task_init_states(args.task_id)
        if len(initial_states) < (2 if args.probe_only else 6):
            raise ValueError('Need disjoint probe, calibration and evaluation initial states')
        env, description = get_libero_env(task, 'openvla', resolution=256)
        # Replaying full physical prefixes restores controller history. Soft
        # resets avoid rebuilding the renderer while retaining seeded resets.
        env.env.hard_reset = False
        queries = VLAQueries(cfg, model, processor, description, UP_CLUSTER, args.query_budget)
        probe_env = LIBEROReplay(env, queries, initial_states[1], args.seed+100)
        probes = []
        for _ in range(args.probe_states):
            probes.append(deepcopy(probe_env.observation))
            probe_env.step(None)
            if probe_env.done:
                break
        physical_base, normalized_base = queries.query(probes[0])
        physical_zero, normalized_zero = queries.query(probes[0], np.zeros(len(UP_CLUSTER)), full=True)
        np.testing.assert_array_equal(physical_base, physical_zero,
                                      err_msg='Zero delta must reproduce unsteered OpenVLA')
        np.testing.assert_array_equal(normalized_base, normalized_zero,
                                      err_msg='Zero delta changed the normalized probe action')
        report.update(prompt=description, zero_delta_matches_baseline=True, status='estimating_pss',
                      probe_states_used=len(probes))
        save_json(output/'summary.json', report)

        basis, spectrum = probe_response(queries, probes, args, report)
        control_dim = basis.shape[1]
        np.savez(output/'response.npz', basis=basis, **spectrum)
        report.update(queries_through_pss=queries.count, control_dim_used=control_dim)
        if args.probe_only:
            verify_frozen(model, versions, report)
            report['status'] = 'probe_only_completed'
            return report
        queries.pss_hook = FFNCoefficientIntervention(model, UP_CLUSTER, basis)
        report['status'] = 'identifying_dynamics'
        save_json(output/'summary.json', report)
        xs, us, ys, groups = [], [], [], []
        rng = np.random.default_rng(args.seed)
        for episode in range(4):
            simulator = LIBEROReplay(env, queries, initial_states[episode+2], args.seed+200+episode)
            for _ in range(args.identification_steps):
                control = rng.uniform(-args.bound, args.bound, control_dim)
                state = simulator.state()
                nxt, _, done, _ = simulator.step(control)
                xs.append(state)
                us.append(control)
                ys.append(nxt)
                groups.append(episode)
                if done:
                    break
        x, u, y, groups = np.asarray(xs), np.asarray(us), np.asarray(ys), np.asarray(groups)
        train = groups < 3
        linear, diagnostics = fit_model(x[train], u[train], y[train], ridge=args.ridge)
        heldout_rmse = float(np.sqrt(np.mean((linear.predict(x[~train], u[~train])-y[~train])**2)))
        diagnostics.update(heldout_rmse_m=heldout_rmse,
                           identity_rmse_m=float(np.sqrt(np.mean((x[~train]-y[~train])**2))))
        report['identification'] = diagnostics
        np.savez(output/'model_and_probes.npz', A=linear.A, B=linear.B, c=linear.c,
                 states=x, controls=u, next_states=y, train_mask=train, basis=basis, **spectrum)
        save_json(output/'summary.json', report)
        if heldout_rmse > args.max_model_rmse:
            raise ValueError('Height model failed the held-out prediction threshold')
        if heldout_rmse > diagnostics['identity_rmse_m']+1e-8:
            raise ValueError('Height model is worse than the no-motion predictor on held-out states')
        if np.linalg.norm(linear.B) < 1e-9:
            raise ValueError('No measurable FFN-control-to-height response')
        report['queries_through_identification'] = queries.count
        report['status'] = 'evaluating'
        methods = {}
        for method in ('baseline', 'pid', 'lqr', 'combined'):
            simulator = LIBEROReplay(env, queries, initial_states[0], args.seed+1000,
                                     task_weight=args.task_weight)
            target = np.array([simulator.target])
            candidates, diagnostics = joint_control.tracking_candidates(
                linear, target, np.array([[args.height_cost]]), np.eye(control_dim),
                args.bound, args.horizon, count=2, scale=args.option_scale)
            report['lqr'] = diagnostics
            lqr = next(c for c in candidates if c.name == 'lqr')
            pid = HeightPID(simulator.target)
            trace, frames, total = [], [], 0.
            initial_queries = queries.count
            for decision in range(args.decisions):
                selection, mode, full = None, 'add', False
                if method == 'baseline':
                    control = None
                elif method == 'pid':
                    control = np.full(len(UP_CLUSTER), pid.step(simulator.state()[0]))
                    mode, full = 'replace', True
                elif method == 'lqr':
                    control = lqr.action(0, simulator.state())
                else:
                    control, selection = select_by_rollout(simulator, candidates, args.horizon)
                state, reward, done, info = simulator.step(control, mode, full)
                total += reward
                record = dict(decision=decision, height=float(state[0]), reward=reward,
                    task_reward=info['task_reward'], success=info['success'],
                    control=None if control is None else np.asarray(control).tolist())
                if selection is not None:
                    record['selection'] = selection
                trace.append(record)
                frames.append(queries.get_image(simulator.observation, 224))
                if done:
                    break
            video = output/f'{method}.mp4'
            imageio.mimwrite(str(video), frames, fps=20)
            reader = imageio.get_reader(str(video))
            decoded_frames = reader.count_frames()
            reader.close()
            if decoded_frames != len(frames):
                raise RuntimeError('Video did not decode to the expected number of frames')
            methods[method] = dict(seed=simulator.seed, initial_state_index=0,
                initial_height=simulator.initial_height, target_height=simulator.target,
                executed_steps=len(trace), task_success=simulator.success, return_value=total,
                mean_height=float(np.mean([row['height'] for row in trace])),
                height_p95_m=float(np.percentile([row['height'] for row in trace], 95)),
                aat_above_initial_m_s=float(sum(max(row['height']-simulator.initial_height, 0.) for row in trace)/20),
                aat_threshold_m=simulator.initial_height, timestep_seconds=.05,
                final_target_error=abs(float(simulator.state()[0])-simulator.target),
                queries=queries.count-initial_queries, equilibrium=diagnostics['equilibrium'],
                equilibrium_residual=diagnostics['equilibrium_residual'],
                equilibrium_exceeds_bound=diagnostics['equilibrium_exceeds_bound'],
                video=str(video), decoded_video_frames=decoded_frames, trace=trace)
            report['methods'] = methods
            save_json(output/'summary.json', report)
        verify_frozen(model, versions, report)
        report['status'] = 'execution_check_completed'
    except Exception as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        if queries is not None:
            report.update(total_vla_queries=queries.count, vla_query_seconds=queries.seconds,
                          full_ffn_hook_calls=queries.full_hook.hook_calls)
        save_json(output/'summary.json', report)
        if env is not None:
            env.close()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=Path(os.environ.get('OPENVLA_WORK', 'openvla_runtime')))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--suite', choices=['libero_spatial', 'libero_object', 'libero_goal'], default='libero_spatial')
    parser.add_argument('--task-id', type=int, default=0)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--control-dim', type=int, default=2)
    parser.add_argument('--probe-states', type=int, default=4)
    parser.add_argument('--delta', type=float, default=1.)
    parser.add_argument('--adaptive-probes', action='store_true',
                        help='Use paired +/- probes at delta, 2x and 4x until a response is found')
    parser.add_argument('--probe-only', action='store_true',
                        help='Save the response basis and exit before identification or evaluation')
    parser.add_argument('--bound', type=float, default=5.)
    parser.add_argument('--ridge', type=float, default=1e-6)
    parser.add_argument('--identification-steps', type=int, default=8)
    parser.add_argument('--max-model-rmse', type=float, default=.01)
    parser.add_argument('--height-cost', type=float, default=100.)
    parser.add_argument('--task-weight', type=float, default=100.)
    parser.add_argument('--horizon', type=int, default=2)
    parser.add_argument('--option-scale', type=float, default=1.)
    parser.add_argument('--decisions', type=int, default=20)
    parser.add_argument('--query-budget', type=int, default=600)
    args = parser.parse_args()
    if not 1 <= args.control_dim <= len(UP_CLUSTER):
        parser.error('Invalid control dimension')
    if min(args.probe_states, args.identification_steps, args.horizon, args.decisions, args.query_budget) < 1:
        parser.error('Query and rollout counts must be positive')
    if not all(np.isfinite(value) and value > 0 for value in (args.delta, args.bound,
                args.max_model_rmse, args.height_cost, args.task_weight, args.option_scale)):
        parser.error('Control scales and error thresholds must be positive and finite')
    if args.ridge < 0 or not np.isfinite(args.ridge):
        parser.error('Invalid ridge coefficient')
    result = run(args)
    print(json.dumps(dict(status=result['status'], output=str(args.output), total_vla_queries=result['total_vla_queries'])))


if __name__ == '__main__':
    main()

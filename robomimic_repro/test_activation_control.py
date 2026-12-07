"""Numerical correctness and branch isolation for the combined control sketch."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from activation_control import (ActivationIntervention, Candidate, LinearModel,
                                candidate_set, controllability_options, dare_gain,
                                dare_policy, finite_horizon_policy, fit_model,
                                select_by_rollout)


def test_identification_recovers_affine_dynamics_on_unseen_transitions():
    rng = np.random.default_rng(7)
    a, b, c = rng.normal(size=(3, 3)), rng.normal(size=(3, 2)), rng.normal(size=3)
    x, u = rng.normal(size=(100, 3)), rng.normal(size=(100, 2))
    y = x @ a.T + u @ b.T + c
    model, diagnostics = fit_model(x[:70], u[:70], y[:70], ridge=0)
    np.testing.assert_allclose(model.predict(x[70:], u[70:]), y[70:], atol=1e-12)
    assert diagnostics['design_rank'] == 6
    assert diagnostics['training_rmse'] < 1e-12


def test_controllability_vectors_are_chronological_input_sequences():
    a = np.array([[1., 0.2], [0., 0.9]])
    b = np.array([[0.], [1.]])
    model = LinearModel(a, b, np.zeros(2))
    matrix, values, options = controllability_options(model, horizon=3, count=8)
    controls = np.array([0.2, -0.4, 0.7])
    state = np.zeros(2)
    for control in controls:
        state = model.predict(state, [control])
    np.testing.assert_allclose(matrix @ controls, state)
    assert matrix.shape == (2, 3) and options.shape == (2, 3, 1)
    np.testing.assert_allclose(values, np.linalg.eigvalsh(matrix @ matrix.T)[::-1])
    for value, option in zip(values, options):
        vector = option.ravel()/np.sqrt(value)
        np.testing.assert_allclose(matrix.T @ matrix @ vector, value*vector, atol=1e-12)


def test_dare_stabilizes_known_system_and_handles_affine_equilibrium():
    model = LinearModel([[1.1]], [[0.5]], [0.2])
    gain, checks = dare_gain(model)
    assert checks['dare_relative_residual'] < 1e-12
    assert abs(1.1-0.5*gain[0, 0]) < 1
    policy, _ = dare_policy(model, np.array([0.3]), bound=2)
    np.testing.assert_allclose(model.predict([0.3], policy.action(0, np.array([0.3]))), [0.3])
    with pytest.raises(ValueError, match='equilibrium'):
        dare_policy(LinearModel(np.eye(2), [[1.], [0.]], [0., 1.]), np.zeros(2), bound=1)


def test_uncontrollable_unstable_mode_is_not_reported_as_successful_lqr():
    with pytest.raises((ValueError, np.linalg.LinAlgError)):
        dare_gain(LinearModel(np.diag([1.2, 0.8]), [[0.], [1.]], np.zeros(2)))


def test_affine_finite_horizon_lqr_matches_independent_batch_quadratic_solution():
    model = LinearModel([[1.1, 0.1], [0., 0.8]], [[0.2], [0.4]], [0.1, -0.2])
    target, initial, horizon = np.array([0.5, -0.3]), np.array([-0.2, 0.6]), 4
    q, r = np.diag([2., 0.5]), np.array([[0.3]])
    policy = finite_horizon_policy(model, target, horizon, bound=100, Q=q, R=r)

    def trajectory(controls):
        states, state = [], initial.copy()
        for control in controls:
            state = model.predict(state, [control])
            states.append(state-target)
        return np.concatenate(states)

    offset = trajectory(np.zeros(horizon))
    response = np.column_stack([trajectory(np.eye(horizon)[i])-offset for i in range(horizon)])
    big_q = np.kron(np.eye(horizon), q)
    expected = -np.linalg.solve(response.T @ big_q @ response + r[0, 0]*np.eye(horizon),
                                response.T @ big_q @ offset)
    state, actual = initial.copy(), []
    for time in range(horizon):
        action = policy.action(time, state)
        actual.append(action[0])
        state = model.predict(state, action)
    np.testing.assert_allclose(actual, expected, atol=1e-12)


class RandomSimulator:
    def __init__(self):
        self.x, self.time, self.rng = np.zeros(1), 0, np.random.default_rng(1)

    def snapshot(self):
        return self.x.copy(), self.time, deepcopy(self.rng.bit_generator.state)

    def restore(self, snapshot):
        self.x, self.time, rng = deepcopy(snapshot)
        self.rng.bit_generator.state = rng

    def state(self):
        return self.x.copy()

    def step(self, control):
        self.x += control + self.rng.normal(size=1)*0.01
        self.time += 1
        return self.state(), -float((self.x[0]-1)**2), False, {}


def test_rollout_uses_common_randomness_restores_state_and_selects_true_return():
    env = RandomSimulator()
    baseline = Candidate('baseline', lambda t, x: np.zeros(1), 1)
    good = Candidate('good', lambda t, x: 1-x, 1)
    before = env.snapshot()
    action, report = select_by_rollout(env, [baseline, good], 3)
    np.testing.assert_array_equal(env.state(), before[0])
    assert env.time == before[1] and env.rng.bit_generator.state == before[2]
    assert report['winner'] == 'good' and action[0] == 1
    _, reversed_report = select_by_rollout(env, [good, baseline], 3)
    assert reversed_report['candidates'][0]['return_value'] == report['candidates'][1]['return_value']
    actual_return = 0.
    for time in range(3):
        actual_return += env.step(good.action(time, env.state()))[1]
    assert actual_return == report['candidates'][1]['return_value']


def test_rollout_restores_state_even_when_candidate_fails():
    env = RandomSimulator()

    def fail(time, state):
        if time == 1:
            raise RuntimeError('query failed')
        return np.ones(1)

    before = env.snapshot()
    with pytest.raises(RuntimeError, match='query failed'):
        select_by_rollout(env, [Candidate('bad', fail, 1)], 2)
    np.testing.assert_array_equal(env.state(), before[0])
    assert env.time == 0 and env.rng.bit_generator.state == before[2]


def test_activation_hook_changes_selected_invocation_and_cleans_up_on_error():
    layer = torch.nn.Identity()
    hook = ActivationIntervention(layer, torch.eye(2), call_index=1)
    state = torch.zeros(1, 3, 2)
    with hook.apply(torch.tensor([[0.3, -0.2]])):
        assert torch.equal(layer(state), state)
        torch.testing.assert_close(layer(state), torch.tensor([[[0.3, -0.2]]]).expand(1, 3, 2))
        assert torch.equal(layer(state), state)
    assert torch.equal(layer(state), state) and not layer._forward_hooks
    with pytest.raises(RuntimeError, match='interrupted'):
        with hook.apply(torch.zeros(1, 2)):
            raise RuntimeError('interrupted')
    assert not layer._forward_hooks and not hook.active
    with pytest.raises(RuntimeError, match='never applied'):
        with hook.apply(torch.zeros(1, 2)):
            layer(state)
    assert not layer._forward_hooks


def test_end_to_end_frozen_policy_demo_improves_toy_return():
    from demo_activation_control import run
    report = run(seed=3, steps=20)
    assert report['decoder_unchanged']
    assert report['identification']['heldout_rmse'] < 1e-12
    assert report['methods']['lqr']['return_value'] > report['methods']['baseline']['return_value']
    assert report['methods']['combined']['return_value'] > report['methods']['baseline']['return_value']
    for decision in report['methods']['combined']['decisions']:
        records = decision['candidates']
        winner = next(record for record in records if record['name'] == decision['winner'])
        assert winner['return_value'] >= records[0]['return_value']


def test_robot_branching_replays_controller_history_and_rejects_physics_mismatch():
    from activation_smoke import ReplaySimulator

    class FakePhysicalEnv:
        def __init__(self):
            self.sim = self

        def reset(self, seed):
            self.x, self.controller, self.count = np.array([seed/100.]), 0., 0
            return self.x.copy(), {}

        def step(self, action):
            # Controller memory is not captured by the observed state.
            self.controller = 0.5*self.controller + action[0]
            self.x += self.controller
            self.count += 4
            return self.x.copy(), -float(self.x[0]**2), False, False, {}

        def get_state(self):
            return {'states': np.r_[self.x, self.controller]}

    env = FakePhysicalEnv()
    simulator = ReplaySimulator(env, lambda x, u: np.full(28, u[0]), seed=3)
    simulator.step(np.array([0.2]))
    simulator.step(np.array([-0.1]))
    snapshot = simulator.snapshot()
    simulator.step(np.array([0.8]))
    simulator.restore(snapshot)
    np.testing.assert_array_equal(simulator.state(), snapshot['state'])
    np.testing.assert_array_equal(env.get_state()['states'], snapshot['physics'])
    assert env.count == 8 and len(simulator.history) == 2
    broken = deepcopy(snapshot)
    broken['physics'][-1] += 1
    with pytest.raises(AssertionError, match='same physics'):
        simulator.restore(broken)

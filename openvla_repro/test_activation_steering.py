"""Check coefficient-level hooks without a real VLA, GPU or simulator."""
import numpy as np
import pytest
import torch

from activation_steering import FFNCoefficientIntervention, HeightPID, neuron_locations


class ToyBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.up = torch.nn.Linear(2, 3, bias=False)
        self.mlp = torch.nn.Module()
        self.mlp.down_proj = torch.nn.Linear(3, 2, bias=False)

    def forward(self, value):
        return self.mlp.down_proj(self.up(value))


class ToyVLA(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = torch.nn.Module()
        self.language_model.model = torch.nn.Module()
        self.language_model.model.layers = torch.nn.ModuleList([ToyBlock(), ToyBlock()])
        self.eval().requires_grad_(False)

    def forward(self, value):
        for layer in self.language_model.model.layers:
            value = layer(value)
        return value


def test_zero_delta_is_exact_baseline_and_flat_mapping_is_layer_major():
    torch.manual_seed(1)
    model = ToyVLA()
    hook = FFNCoefficientIntervention(model, [1, 5])
    locations = neuron_locations(model, [1, 5])
    assert locations[0][:2] == (0, 1) and locations[1][:2] == (1, 2)
    state = torch.randn(1, 4, 2)
    expected = model(state)
    with hook.apply([0., 0.]):
        assert torch.equal(model(state), expected)
    assert torch.equal(model(state), expected)


def test_replacement_changes_only_selected_coefficients_at_all_token_positions():
    torch.manual_seed(2)
    model = ToyVLA()
    first, second = model.language_model.model.layers
    state = torch.randn(1, 3, 2)
    coefficients = first.up(state).clone()
    coefficients[..., 1] = 4.
    expected = second(first.mlp.down_proj(coefficients))
    before = {key: value.clone() for key, value in model.state_dict().items()}
    hook = FFNCoefficientIntervention(model, [1])
    with hook.apply([4.], mode='replace'):
        torch.testing.assert_close(model(state), expected)
    assert all(torch.equal(before[key], value) for key, value in model.state_dict().items())
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())


def test_pss_basis_maps_coordinates_to_coefficients_and_hooks_clean_up_on_failure():
    torch.manual_seed(3)
    model = ToyVLA()
    first, second = model.language_model.model.layers
    basis = torch.tensor([[1.], [-2.]])
    hook = FFNCoefficientIntervention(model, [0, 2], basis)
    state = torch.randn(1, 2)
    values = first.up(state).clone()
    values[:, 0] += .3
    values[:, 2] -= .6
    expected = second(first.mlp.down_proj(values))
    with hook.apply([.3]):
        torch.testing.assert_close(model(state), expected)
    with pytest.raises(RuntimeError, match='failed'):
        with hook.apply([.3]):
            raise RuntimeError('failed')
    assert not first.mlp.down_proj._forward_pre_hooks and not hook.active
    with pytest.raises(RuntimeError, match='No selected'):
        with hook.apply([.3]):
            pass
    assert not first.mlp.down_proj._forward_pre_hooks


def test_invalid_neurons_and_controls_fail_before_policy_query():
    model = ToyVLA()
    with pytest.raises(ValueError, match='unique'):
        neuron_locations(model, [1, 1])
    with pytest.raises(ValueError, match='actual'):
        neuron_locations(model, [6])
    hook = FFNCoefficientIntervention(model, [1])
    with pytest.raises(ValueError, match='Control'):
        with hook.apply([float('nan')]):
            pass


def test_height_pid_uses_paper_gains_and_saturates():
    pid = HeightPID(target=2.)
    assert pid.step(1.) == 4.5
    assert pid.step(1.5) == 2.25
    assert pid.step(-100.) == 20.
    assert HeightPID(target=1.).step(2.) == 0.


def test_libero_replay_restores_warmup_and_full_controller_history():
    from activation_control_pilot import LIBEROReplay

    class FakeEnv:
        def seed(self, value):
            self.seed_value = value

        def obs(self):
            return {'robot0_eef_pos': np.array([0., 0., self.height])}

        def reset(self):
            self.height, self.count, self.memory = 0., 0, 0.
            return self.obs()

        def set_init_state(self, value):
            self.height = float(value[0])
            return self.obs()

        def step(self, action):
            self.memory = .5*self.memory + action[0]
            self.height += .01*self.memory
            self.count += 1
            return self.obs(), 0., False, {}

        def get_sim_state(self):
            return np.array([self.height, self.count, self.memory])

        def check_success(self):
            return False

    class Queries:
        def query(self, observation, control, mode, full):
            return np.r_[control[0], np.zeros(6)], np.zeros(7)

    env = FakeEnv()
    simulator = LIBEROReplay(env, Queries(), np.array([1.]), seed=7)
    assert env.count == 20 and simulator.target == 2.
    simulator.step(np.array([.2]))
    simulator.step(np.array([-.1]))
    snapshot = simulator.snapshot()
    simulator.step(np.array([.5]))
    simulator.restore(snapshot)
    np.testing.assert_array_equal(env.get_sim_state(), snapshot['physics'])
    assert env.count == 22 and len(simulator.history) == 2
    assert simulator.target == 2. and env.seed_value == 7

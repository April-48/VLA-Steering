"""Scientific invariants: finite-difference orientation and Gaussian reconstruction."""
import pytest
import torch
from pss import estimate_basis, reconstruct, select_basis


def test_linear_decoder_recovers_known_gram():
    torch.manual_seed(42)
    matrix=torch.randn(28,28)
    gram,values,basis=estimate_basis(lambda s,w:w@matrix.T,
                                   torch.randn(64,19),torch.randn(64,28))
    torch.testing.assert_close(gram,(matrix.T@matrix).double(),atol=1e-3,rtol=1e-4)
    torch.testing.assert_close(basis.T@basis,torch.eye(28),atol=1e-5,rtol=1e-5)
    assert torch.all(values[:-1]>=values[1:])


def test_complement_preserves_control_coordinates_and_gaussian_prior():
    torch.manual_seed(42)
    basis=torch.linalg.qr(torch.randn(28,28)).Q
    z=torch.randn(100000,8); eps=torch.randn(100000,20)
    w=reconstruct(z,basis,eps)
    torch.testing.assert_close(w@basis[:,:8],z,atol=1e-5,rtol=1e-5)
    covariance=torch.cov(w.T)
    torch.testing.assert_close(covariance,torch.eye(28),atol=0.02,rtol=0)
    assert w.mean(0).abs().max()<0.02


def test_full_latent_is_not_rotated_pss_k28():
    torch.manual_seed(42)
    basis=torch.linalg.qr(torch.randn(28,28)).Q
    w=torch.randn(4,28)
    rotated=reconstruct(w,basis,torch.empty(4,0))
    assert not torch.allclose(w,rotated)


def test_batched_rectangular_decoder_recovers_input_gram_without_gradients():
    # D=5 initial-noise coordinates, M=6 decoded actions, tensor observations.
    torch.manual_seed(7)
    network = torch.nn.Linear(5, 6, bias=False).double()
    states = torch.randn(7, 2, 3, dtype=torch.float64)
    noises = torch.randn(7, 5, dtype=torch.float64, requires_grad=True)
    calls = []

    def decode(state, noise):
        assert not torch.is_grad_enabled()
        calls.append(len(noise))
        return (network(noise) + state.flatten(1)).reshape(-1, 2, 3)

    gram, values, basis = estimate_basis(decode, states, noises, batch_size=3)
    expected = network.weight.T @ network.weight
    torch.testing.assert_close(gram, expected, atol=1e-12, rtol=1e-12)
    assert calls == [18, 18, 6]
    assert values.shape == (5,) and basis.shape == (5, 5)
    assert network.weight.grad is None and noises.grad is None


def test_probe_measures_clipped_decoder_and_batching_preserves_response():
    torch.manual_seed(3)
    states = torch.randn(7, 3, dtype=torch.float64)
    noises = torch.randn(7, 5, dtype=torch.float64)
    matrix = torch.randn(5, 6, dtype=torch.float64)

    def decode(state, noise):
        return (noise @ matrix + state[:, :1]).clamp(-1, 1).reshape(-1, 2, 3)

    one = estimate_basis(decode, states, noises)
    batched = estimate_basis(decode, states, noises, batch_size=4)
    torch.testing.assert_close(one[0], batched[0], atol=1e-10, rtol=1e-6)
    torch.testing.assert_close(one[1], batched[1], atol=1e-10, rtol=1e-6)


@pytest.mark.parametrize('k', [0, 2, 4, 8, 16, 28])
def test_reconstruction_preserves_control_and_complement_for_dimension_sweep(k):
    torch.manual_seed(11)
    basis = torch.linalg.qr(torch.randn(28, 28)).Q
    control, complement = torch.randn(2, 3, k), torch.randn(2, 3, 28-k)
    noise = reconstruct(control, basis, complement)
    torch.testing.assert_close(noise @ basis[:, :k], control, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(noise @ basis[:, k:], complement, atol=2e-6, rtol=1e-5)


def test_top_random_least_rank_known_response_and_preserve_global_rng():
    basis = torch.eye(6)
    gram = torch.diag(torch.tensor([36., 25., 16., 9., 4., 1.]))
    state = torch.get_rng_state().clone()
    random = select_basis(basis, 'random', seed=5)
    assert torch.equal(state, torch.get_rng_state())
    torch.testing.assert_close(random, select_basis(basis, 'random', seed=5))
    torch.testing.assert_close(random.T @ random, torch.eye(6), atol=1e-6, rtol=1e-6)
    energies = [(v[:, :2].T @ gram @ v[:, :2]).trace() for v in (
        select_basis(basis, 'top'), random, select_basis(basis, 'least'))]
    assert energies[0] > energies[1] > energies[2]
    assert energies[0] == 61 and energies[2] == 5


@pytest.mark.parametrize('delta', [0, -0.1, float('nan'), float('inf')])
def test_invalid_finite_difference_step_is_rejected(delta):
    with pytest.raises(ValueError, match='delta'):
        estimate_basis(lambda s, w: w, torch.ones(2, 3), torch.ones(2, 4), delta)


@pytest.mark.parametrize('decoder', [lambda s, w: w * float('nan'), lambda s, w: w * 0])
def test_nonfinite_or_unresponsive_decoder_is_rejected(decoder):
    with pytest.raises(ValueError, match='nonfinite|zero response'):
        estimate_basis(decoder, torch.ones(2, 3), torch.ones(2, 4))


def test_invalid_probe_and_reconstruction_shapes_are_rejected():
    with pytest.raises(ValueError, match='nonempty'):
        estimate_basis(lambda s, w: w, torch.ones(0, 3), torch.ones(0, 4))
    with pytest.raises(ValueError, match='batch size'):
        estimate_basis(lambda s, w: w, torch.ones(3, 3), torch.ones(2, 4))
    with pytest.raises(ValueError, match='partition'):
        reconstruct(torch.ones(2, 3), torch.eye(4), torch.ones(2, 2))
    with pytest.raises(ValueError, match='orthonormal'):
        select_basis(torch.ones(4, 4))

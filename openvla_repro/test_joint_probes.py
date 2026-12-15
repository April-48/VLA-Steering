"""Exercise the real pre-hook and pilot query path with quantized CPU outputs."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from activation_control_pilot import LIBEROReplay, VLAQueries, probe_response, verify_frozen
from activation_steering import FFNCoefficientIntervention


def quantized_queries(scale=.3, budget=50):
    # One observable coefficient and one null direction. A unit intervention
    # is below the threshold for rounding to the next action bin.
    block = torch.nn.Module()
    block.mlp = torch.nn.Module()
    block.mlp.down_proj = torch.nn.Linear(2, 7, bias=False)
    with torch.no_grad():
        block.mlp.down_proj.weight.zero_()
        block.mlp.down_proj.weight[2, 0] = scale
    model = torch.nn.Module()
    model.language_model = torch.nn.Module()
    model.language_model.model = torch.nn.Module()
    model.language_model.model.layers = torch.nn.ModuleList([block])
    model.eval().requires_grad_(False)
    model.get_action_stats = lambda key: dict(q01=-np.ones(7), q99=np.ones(7))
    q = VLAQueries.__new__(VLAQueries)
    q.full_hook = FFNCoefficientIntervention(model, [0, 1])
    q.pss_hook = None
    q.count, q.budget, q.seconds = 0, budget, 0.
    q.cfg = SimpleNamespace(pretrained_checkpoint='cpu', unnorm_key='cpu')
    q.model, q.processor, q.description = model, None, 'move up'
    q.get_image = lambda obs, size: obs
    q.get_action = lambda *a, **kw: block.mlp.down_proj(torch.zeros(1, 2))[0].round().numpy()
    # Deliberately discard physical motion to verify that the PSS uses the
    # normalized output and not the transformed environment command.
    q.normalize_gripper = lambda raw, binarize: raw
    q.invert_gripper = lambda raw: np.zeros(7)
    return q


def probe(q, report, adaptive=True):
    args = SimpleNamespace(adaptive_probes=adaptive, control_dim=2, seed=7, delta=1.)
    report['source_sha256'] = {}
    return probe_response(q, [object(), object()], args, report)


def test_single_scale_forward_reproduces_zero_gram():
    q = quantized_queries()
    with pytest.raises(ValueError, match='zero response Gram'):
        probe(q, {}, adaptive=False)
    assert q.count == 6


def test_adaptive_recovers_one_observable_axis_and_keeps_frozen_model():
    pytest.importorskip('steering.audit')
    q, report = quantized_queries(), {}
    versions = [p._version for p in q.model.parameters()]
    basis, spectrum = probe(q, report)
    assert basis.shape == (2, 1) and 'gram' not in spectrum
    assert report['effective_rank'] == 1 and report['pss_probe_delta'] == 2.
    assert report['probe_attempts'][0]['response_norm'] == 0.
    assert [r['queries_so_far'] for r in report['probe_attempts']] == [8, 16]
    assert q.count == q.full_hook.hook_calls == 16
    np.testing.assert_allclose(np.abs(basis[:, 0]), [1., 0.])
    q.pss_hook = FFNCoefficientIntervention(q.model, [0, 1], basis)
    _, action = q.query(None, np.array([2.]))
    assert abs(action[2]) == 1 and not q.pss_hook.active
    verify_frozen(q.model, versions, report)


def test_all_probe_scales_fail_explicitly_and_are_logged():
    pytest.importorskip('steering.audit')
    q, report = quantized_queries(scale=0.), {}
    with pytest.raises(ValueError, match='No measurable'):
        probe(q, report)
    assert report['effective_rank'] == 0 and q.count == 24
    assert [r['epsilon'] for r in report['probe_attempts']] == [1, 2, 4]
    assert all(r['response_norm'] == 0 for r in report['probe_attempts'])


def test_adaptive_probes_honor_original_query_budget():
    pytest.importorskip('steering.audit')
    q = quantized_queries(budget=10)
    with pytest.raises(RuntimeError, match='budget exhausted'):
        probe(q, {})
    assert q.count == 10 and not q.full_hook.active


@pytest.mark.parametrize('done,success', [(True, False), (False, True)])
def test_timeout_and_task_success_are_distinct(done, success):
    obs = {'robot0_eef_pos': np.array([0., 0., 1.])}
    env = SimpleNamespace(seed=lambda seed: None, reset=lambda: obs, set_init_state=lambda _: obs,
                          step=lambda action: (obs, 0., done, {}), check_success=lambda: success)
    queries = SimpleNamespace(query=lambda *args: (np.zeros(7), np.zeros(7)))
    replay = LIBEROReplay(env, queries, None, 7, warmup=0)
    _, reward, stopped, info = replay.step(None)
    assert stopped and info['success'] is success
    assert reward == (-1 + 100 * success)

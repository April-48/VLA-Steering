"""Interface checks for the optional two-repository comparison."""
import csv
import json

import numpy as np
import pytest

pytest.importorskip('steering.audit')
from steering.backends.toy import ToyFactory
from steering.budget import CountedPolicy, BudgetExceeded
from steering.research_planner import ResearchConfig

from activation_control import select_by_rollout
from compare_steering import refit, run


def test_paired_runner_records_costs_and_matching_initial_conditions(tmp_path):
    pytest.importorskip('matplotlib')
    path = tmp_path/'run'
    summary = run(path, seeds=(7,), steps=2)
    assert set(summary) == {'baseline', 'lqr', 'combined', 'fixed', 'joint'}
    assert all(r['paired_n'] == 2 and r['errors'] == 0 for r in summary.values())
    with (path/'episodes.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10 and len({row['initial_state'] for row in rows}) == 1
    for row in rows:
        trace = [json.loads(line) for line in (path/row['trace']).read_text().splitlines()]
        assert len(trace) == 2 and row['parameter_fingerprint_unchanged'] == 'True'
        assert int(row['policy_queries']) == sum(1 + r['planning_queries'] for r in trace)
        assert all(r['delta_norm'] <= 1.5 + 1e-6 for r in trace)
    with pytest.raises(FileExistsError):
        run(path, seeds=(7,), steps=2)


def test_joint_planning_restores_environment_when_budget_runs_out():
    ep = ToyFactory(dict(name='toy', noise=.01)).episode('green', 7, 0)
    policy = CountedPolicy(ep.policy)
    cfg = ResearchConfig(q_weights=(5, 5, .5, .5), subspace_rank=2)
    initial = ep.sim.snapshot()
    env, opts, _ = refit(ep, policy, cfg, np.random.default_rng(7), 'joint', 7)
    policy.limit = policy.calls + 2
    with pytest.raises(BudgetExceeded):
        select_by_rollout(env, opts, cfg.horizon)
    assert policy.calls == policy.limit
    np.testing.assert_array_equal(ep.sim.x, initial[0])
    assert ep.sim.snapshot()[1:] == initial[1:]

"""Activation intervention, affine identification, LQR and simulator branching.

This is an implementation of the supplied algorithm sketch, not a reproduction
of an unspecified Activation Control paper. State, target and hook semantics
must be chosen by the model adapter. Arrays in the control core use float64.
"""
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch
from scipy.linalg import solve_discrete_are


def array(value, ndim=None):
    result = np.asarray(value, dtype=np.float64)
    if not np.isfinite(result).all() or (ndim is not None and result.ndim != ndim):
        raise ValueError('Expected a finite array with the required dimensions')
    return result


@dataclass(frozen=True)
class LinearModel:
    A: np.ndarray
    B: np.ndarray
    c: np.ndarray

    def __post_init__(self):
        a, b, c = array(self.A, 2), array(self.B, 2), array(self.c, 1)
        n = len(c)
        if n == 0 or a.shape != (n, n) or b.shape[0] != n or b.shape[1] == 0:
            raise ValueError('Incompatible A, B, c shapes')
        for name, value in (('A', a), ('B', b), ('c', c)):
            object.__setattr__(self, name, value.copy())

    def predict(self, state, control):
        return array(state) @ self.A.T + array(control) @ self.B.T + self.c


def fit_model(states, controls, next_states, ridge=1e-6):
    """Fit x_next = A x + B u + c; do not regularize the intercept.

    Report rank rather than claiming that ridge resolves lack of excitation.
    Evaluation must use separate transitions / episode seeds.
    """
    x, u, y = array(states, 2), array(controls, 2), array(next_states, 2)
    if x.shape != y.shape or len(x) != len(u) or min(x.shape + u.shape) < 1:
        raise ValueError('Transition arrays must have matching nonempty batches')
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError('ridge must be finite and nonnegative')
    design = np.column_stack((x, u, np.ones(len(x))))
    penalty = np.eye(design.shape[1]) * np.sqrt(ridge)
    penalty[-1, -1] = 0
    coefficients = np.linalg.lstsq(
        np.vstack((design, penalty)),
        np.vstack((y, np.zeros((design.shape[1], y.shape[1])))), rcond=None)[0]
    n = x.shape[1]
    model = LinearModel(coefficients[:n].T, coefficients[n:-1].T, coefficients[-1])
    return model, dict(samples=len(x), design_columns=design.shape[1],
                       design_rank=int(np.linalg.matrix_rank(design)),
                       training_rmse=float(np.sqrt(np.mean((model.predict(x, u)-y)**2))))


def controllability_options(model, horizon, count):
    """Return sqrt(lambda)*v as chronological (H, m) control sequences.

    C = [A**(H-1) B, ..., B] maps [u_0, ..., u_(H-1)] to x_H.
    Right singular vectors are input SEQUENCES, not hidden-state directions.
    Their squared singular values are eigenvalues of C.T C. The state-space
    controllability Gramian is C C.T. SVD avoids building the large C.T C.
    """
    if not isinstance(horizon, int) or horizon < 1 or not isinstance(count, int) or count < 1:
        raise ValueError('horizon and count must be positive integers')
    blocks, block = [], model.B.copy()
    for _ in range(horizon):
        blocks.append(block)
        block = model.A @ block
    matrix = np.concatenate(blocks[::-1], axis=1)
    _, singular, right = np.linalg.svd(matrix, full_matrices=False)
    tolerance = max(matrix.shape) * np.finfo(float).eps * (singular[0] if len(singular) else 0)
    rank = int(np.count_nonzero(singular > tolerance))
    k = min(count, rank)
    options = (singular[:k, None] * right[:k]).reshape(k, horizon, model.B.shape[1])
    return matrix, singular**2, options


def costs(model, Q=None, R=None):
    n, m = model.B.shape
    q = np.eye(n) if Q is None else array(Q, 2)
    r = np.eye(m) if R is None else array(R, 2)
    if q.shape != (n, n) or r.shape != (m, m):
        raise ValueError('Q and R must match state and control dimensions')
    if not np.allclose(q, q.T) or not np.allclose(r, r.T):
        raise ValueError('Q and R must be symmetric')
    if np.linalg.eigvalsh(q).min() < -1e-10 or np.linalg.eigvalsh(r).min() <= 0:
        raise ValueError('Q must be positive semidefinite and R positive definite')
    return q, r


def dare_gain(model, Q=None, R=None):
    """Solve DARE and explicitly check its residual and closed-loop stability.

    Failure is propagated: an unstabilizable model must not silently become a
    successful LQR result. This gain regulates deviations about an equilibrium.
    """
    q, r = costs(model, Q, R)
    a, b = model.A, model.B
    p = solve_discrete_are(a, b, q, r)
    gain = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
    residual = a.T @ p @ a - p - a.T @ p @ b @ gain + q
    relative = np.linalg.norm(residual) / max(1., np.linalg.norm(p), np.linalg.norm(q))
    radius = float(np.max(np.abs(np.linalg.eigvals(a-b @ gain))))
    if not np.isfinite(relative) or relative > 1e-7 or radius >= 1:
        raise ValueError('DARE did not produce a verified stabilizing solution')
    return gain, dict(dare_relative_residual=float(relative), closed_loop_radius=radius)


def dare_policy(model, target, bound, Q=None, R=None):
    """Track a reachable equilibrium, including affine feedforward control."""
    target = array(target, 1)
    drift = target - model.A @ target - model.c
    equilibrium = np.linalg.lstsq(model.B, drift, rcond=None)[0]
    error = float(np.linalg.norm(model.B @ equilibrium - drift))
    if error > 1e-6 * max(1., np.linalg.norm(drift)):
        raise ValueError('Target is not an equilibrium; use explicit finite-horizon tracking')
    if np.max(np.abs(equilibrium)) > bound:
        raise ValueError('Target equilibrium exceeds the intervention bound')
    gain, diagnostics = dare_gain(model, Q, R)
    diagnostics['equilibrium_residual'] = error
    return Candidate('lqr', lambda t, state: equilibrium - gain @ (state-target), bound), diagnostics


def finite_horizon_policy(model, target, horizon, bound, Q=None, R=None):
    """Affine finite-horizon quadratic tracking, explicitly distinct from DARE.

    Minimize sum(||x_t-target||_Q^2 + ||u_t||_R^2) plus terminal Q cost.
    Clipping is an execution bound, so the clipped policy is not exact constrained
    LQR. True simulator returns, rather than this surrogate, select candidates.
    """
    if not isinstance(horizon, int) or horizon < 1:
        raise ValueError('horizon must be a positive integer')
    target = array(target, 1)
    q, r = costs(model, Q, R)
    if target.shape != model.c.shape:
        raise ValueError('Target must match the state dimension')
    a, b, c = model.A, model.B, model.c
    p, linear, policies = q.copy(), -q @ target, []
    for _ in range(horizon):
        s = r + b.T @ p @ b
        gain = np.linalg.solve(s, b.T @ p @ a)
        feedforward = np.linalg.solve(s, b.T @ (p @ c + linear))
        policies.append((gain, feedforward))
        linear = -q @ target + a.T @ (p @ c + linear) - a.T @ p @ b @ feedforward
        p = q + a.T @ p @ a - a.T @ p @ b @ gain
        p = (p+p.T)/2
    policies.reverse()
    return Candidate('lqr', lambda t, state: -policies[t][0] @ state - policies[t][1], bound)


@dataclass
class Candidate:
    name: str
    policy: object
    bound: float

    def __post_init__(self):
        if not np.isfinite(self.bound) or self.bound <= 0:
            raise ValueError('Intervention bound must be positive and finite')

    def action(self, time, state):
        return np.clip(array(self.policy(time, state), 1), -self.bound, self.bound)


def candidate_set(model, lqr, horizon, count=4, scale=0.25):
    """Include baseline and LQR alongside signed controllability options."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Option scale must be positive and finite')
    m = model.B.shape[1]
    result = [Candidate('baseline', lambda t, state: np.zeros(m), lqr.bound), lqr]
    _, _, options = controllability_options(model, horizon, count)
    for index, option in enumerate(options):
        for sign in (1, -1):
            sequence = sign * scale * option
            result.append(Candidate(f'option_{index}_{sign:+d}',
                                    lambda t, state, seq=sequence: seq[t], lqr.bound))
    return result


def select_by_rollout(env, candidates, horizon, discount=1.):
    """Evaluate candidates from the same snapshot and leave env unchanged.

    Adapter contract: snapshot()/restore(snapshot) include simulator, policy and
    RNG state, or deterministically replay the full physical action prefix.
    state() returns xi. step(u) returns (xi_next, reward, done, info).
    The caller applies only the winning first control, then replans.
    """
    candidates = list(candidates)
    if not candidates or not isinstance(horizon, int) or horizon < 1:
        raise ValueError('Need candidates and a positive integer horizon')
    if not np.isfinite(discount) or not 0 < discount <= 1:
        raise ValueError('discount must lie in (0, 1]')
    snapshot, records = env.snapshot(), []
    try:
        for candidate in candidates:
            env.restore(snapshot)
            value, first = 0., None
            for time in range(horizon):
                control = candidate.action(time, env.state())
                if first is None:
                    first = control.copy()
                _, reward, done, _ = env.step(control)
                if not np.isfinite(reward):
                    raise ValueError('Nonfinite simulator reward')
                value += discount**time * float(reward)
                if done:
                    break
            records.append(dict(name=candidate.name, return_value=value,
                                steps=time+1, first_control=first.tolist()))
    finally:
        env.restore(snapshot)
    winner = max(range(len(records)), key=lambda i: records[i]['return_value'])
    return np.asarray(records[winner]['first_control']), dict(winner=records[winner]['name'],
                                                            candidates=records)


class ActivationIntervention:
    """Add u @ basis.T to a tensor-output layer's last feature dimension.

    All token/spatial positions are modified, at every invocation of the layer
    unless call_index selects exactly one invocation in a policy query. Tuple
    outputs and architecture-specific token selection require an explicit adapter.
    """

    def __init__(self, layer, basis, call_index=None):
        basis = torch.as_tensor(basis).detach().clone()
        if basis.ndim != 2 or min(basis.shape) < 1 or not torch.isfinite(basis).all():
            raise ValueError('Expected a finite (hidden_width, control_dim) basis')
        if call_index is not None and (not isinstance(call_index, int) or call_index < 0):
            raise ValueError('call_index must be nonnegative or None')
        self.layer, self.basis, self.call_index = layer, basis, call_index
        self.active = False

    @contextmanager
    def apply(self, control):
        if self.active:
            raise RuntimeError('Nested interventions on the same controller are unsupported')
        control = torch.as_tensor(control).detach()
        if control.ndim == 1:
            control = control[None]
        if control.ndim != 2 or control.shape[1] != self.basis.shape[1] or not torch.isfinite(control).all():
            raise ValueError('Control must have shape (batch, control_dim) and be finite')
        calls, modified = 0, 0

        def hook(module, inputs, output):
            nonlocal calls, modified
            index, calls = calls, calls+1
            if self.call_index is not None and index != self.call_index:
                return output
            if not isinstance(output, torch.Tensor) or output.ndim < 2:
                raise ValueError('Hook layer must return a tensor with batch and feature axes')
            if output.shape[-1] != self.basis.shape[0] or output.shape[0] != control.shape[0]:
                raise ValueError('Hook output shape does not match intervention basis/control')
            delta = control.to(output) @ self.basis.to(output).T
            modified += 1
            return output + delta.reshape(output.shape[0], *([1]*(output.ndim-2)), output.shape[-1])

        handle = self.layer.register_forward_hook(hook)
        self.active = True
        try:
            yield
            if modified == 0:
                raise RuntimeError('Selected activation hook was never applied')
        finally:
            handle.remove()
            self.active = False

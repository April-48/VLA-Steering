"""Shared controls for the paired CPU study and the optional OpenVLA probe."""
import numpy as np

from activation_control import Candidate, candidate_set, dare_gain


def tracking_candidates(model, target, Q, R, bound, horizon, count, scale):
    """Use the pilot's affine feedforward, checked gain and signed options.

    At an infeasible equilibrium this is approximate feedback. Report the
    residual and control size rather than making a stability claim about it.
    """
    gain, diagnostics = dare_gain(model, Q=Q, R=R)
    drift = target - model.A @ target - model.c
    equilibrium = np.linalg.lstsq(model.B, drift, rcond=None)[0]
    diagnostics.update(
        equilibrium=equilibrium.tolist(),
        equilibrium_residual=float(np.linalg.norm(model.B @ equilibrium - drift)),
        equilibrium_exceeds_bound=bool(np.any(np.abs(equilibrium) > bound)),
    )
    feedback = Candidate('lqr', lambda t, x: equilibrium - gain @ (x - target), bound)
    return candidate_set(model, feedback, horizon, count=count, scale=scale), diagnostics


def adaptive_basis(policy, observations, prompt, *, rank, epsilons, seed, report):
    """Probe every selected coefficient with symmetric differences.

    The partner package returns only the observable singular directions.
    Never pad a rank-deficient response with a zero-response control.
    """
    from steering.audit import NoResponse, adaptive_subspace

    scales = np.asarray(epsilons, dtype=float)
    if (scales.ndim != 1 or not scales.size or not np.isfinite(scales).all()
            or np.any(scales <= 0) or np.any(np.diff(scales) <= 0)):
        raise ValueError('Expected strictly increasing positive finite probe magnitudes')
    if not 1 <= rank <= policy.activation_dim:
        raise ValueError('Invalid requested response rank')
    report.update(probe_difference='central', requested_rank=rank,
                  probe_epsilons=scales.tolist())
    try:
        sub, attempts = adaptive_subspace(
            policy, observations, prompt, rank=rank, probes=policy.activation_dim,
            epsilons=scales, rng=np.random.default_rng(seed), difference='central')
    except NoResponse as error:
        report.update(probe_attempts=error.attempts, effective_rank=0)
        raise
    if not np.isfinite(sub.singular_values).all() or not np.isfinite(sub.basis).all():
        raise ValueError('Nonfinite adaptive probe result')
    report.update(probe_attempts=attempts, effective_rank=sub.basis.shape[1],
                  retained_singular_values=sub.singular_values.tolist(),
                  retained_energy=sub.explained_fraction)
    return sub


class NormalizedFFNPolicy:
    """Expose normalized OpenVLA output to the response audit only."""
    def __init__(self, queries):
        self.queries = queries
        self.activation_dim = len(queries.full_hook.indices)

    def action(self, observation, prompt, delta=None):
        # The pilot binds the task text when it constructs VLAQueries.
        if prompt != self.queries.description:
            raise ValueError('Probe prompt does not match the bound OpenVLA task')
        _, normalized = self.queries.query(observation, delta, mode='add', full=True)
        return normalized

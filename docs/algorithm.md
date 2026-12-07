# Control formulation

## Intervention and response basis

A frozen policy receives a low-dimensional intervention `u` through a selected activation basis. The generic PyTorch hook adds `u @ basis.T` to a tensor layer's last feature axis. The OpenVLA adapter instead changes selected FFN intermediate coefficients before `down_proj`; it explicitly distinguishes additive deltas from coefficient replacement.

For representative observations, forward finite differences measure the change in decoded actions along each candidate intervention coordinate. `pss.estimate_basis` averages the uncentered response Gram and retains its leading eigenvectors. This is an action-response criterion, not a guarantee that a direction improves task reward.

The Gaussian-complement reconstruction in the original PSS noise interface applies to initial sampling noise. The activation adapters do not assume that arbitrary hidden activations have a standard Gaussian prior.

## Local affine dynamics

Fit `x_next = A x + B u + c` with ridge regression, leaving the affine intercept unregularized. The observed state `x` and intervention `u` are defined by each adapter. The dynamics include the frozen policy and simulator together. Identification records the design rank and checks predictions on held-out episode seeds; regularization does not establish sufficient excitation.

## Controllability options

For `n` state variables, `m` control coordinates and horizon `H`, construct

```text
C = [A^(H-1) B, ..., A B, B]            shape: (n, H*m)
U = [u_0, ..., u_(H-1)]                shape: (H*m,)
delta_x_H = C @ U
```

The block order makes the controls chronological. `C.T @ C` has input-sequence eigenvectors; `C @ C.T` is the state-space controllability Gramian. Their vectors live in different spaces. The implementation uses SVD of `C` and reshapes each scaled right singular vector to `(H,m)` before execution.

## Controllers and selection

The DARE controller checks the Riccati residual and eigenvalues of `A-BK`. Equilibrium tracking includes affine feedforward and rejects unreachable or out-of-bound equilibria in `dare_policy`. The OpenVLA pilot separately records equilibrium feasibility and saturation. These linear-model diagnostics do not prove stability of a nonlinear, saturated VLA.

`finite_horizon_policy` is explicitly finite-horizon affine quadratic tracking. It is not silently substituted when DARE fails. Clipping the resulting control is an execution bound, not an exact constrained quadratic-programming solution.

Candidate selection compares no intervention, LQR and signed controllability options using actual simulator returns. Every candidate starts from the same snapshot. The snapshot contract includes simulator, controller, policy and random-number-generator state, or validated deterministic replay of the physical action prefix. Selection restores the original state even if a candidate fails. Only the selected first intervention is executed before replanning; ties favor no intervention.

Lookahead transitions and policy queries are additional computational and simulator costs. They must be counted when comparing this method with an RL or unsteered baseline.

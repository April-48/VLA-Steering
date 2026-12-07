# Validation status

This file separates source implementation, execution checks and performance evidence.

## CPU

The imported source has 35 tests: 19 PSS mathematical checks, 10 control-core/branching checks and 6 OpenVLA interface/PID/replay checks. They run without simulator packages or model checkpoints. Coverage includes independent batch solutions for finite-horizon quadratic tracking, held-out affine predictions, DARE stability checks, zero-delta equivalence, hook cleanup and simulator branch isolation.

The synthetic demo uses a small frozen neural policy driving a four-state linear plant. It verifies identification, control and frozen weights. It does not establish robot performance or an additional benefit from lookahead over LQR.

## RoboMimic

The recorded short simulator check completed with frozen decoder weights unchanged. Baseline, quadratic tracking and combined selection all returned `-12` over 12 executed low-level actions. Held-out dynamics RMSE was approximately `0.04388` normalized units, versus `0.07176` for the no-motion predictor. This is execution evidence, not a success-rate estimate or a demonstrated advantage.

## OpenVLA

The recorded GPU pilot loaded OpenVLA, issued 50 queries and verified that a zero additive intervention exactly reproduced the baseline physical action. It then failed while constructing the response subspace:

```text
ValueError: Invalid or zero response Gram matrix
```

Consequently, held-out height-dynamics identification, DARE/LQR evaluation and paired method comparisons did not run. No completed OpenVLA closed-loop result or success-rate improvement is claimed. The failure still needs diagnosis on the actual checkpoint; quantized action output, intervention magnitude and selected neurons are investigation points, not established causes.

## Remaining work

1. Resolve and audit the invalid/zero OpenVLA response before attempting identification.
2. Validate held-out height predictions and the fitted control effect.
3. Complete paired baseline/PID/LQR/combined evaluations.
4. Run full episodes across tasks and initial states, accounting for lookahead costs, before estimating success rates.

The original run records remain in the source workspace. Checkpoints, datasets, videos and raw cluster logs are not bundled with this source repository.

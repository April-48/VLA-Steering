# Joint steering experiment

On this CPU benchmark, replacing the fixed probe with the adaptive probe kept the same success count and cost more model calls. The clearest reason to use the adaptive path is to diagnose the zero-response failure on the OpenVLA checkpoint. That GPU experiment is still open.

## Integration boundary

This branch starts from [April-48/VLA-Steering at 84af998](https://github.com/April-48/VLA-Steering/tree/84af9980dca774177b7d42e310171e2531e3a805) and imports [MadhumithaThota/vla-activation-steering at 52301eb](https://github.com/MadhumithaThota/vla-activation-steering/tree/52301eb27e36244530c67cf7e3662b4b4b76707c) as an optional pinned package. Both projects already implement response subspaces, system identification and feedback control. The integration keeps one controller per run.

| Stage | Implementation |
| --- | --- |
| CPU environments, frozen policies, branch sampling and metrics | Madhu's `steering` package |
| Adaptive response measurement | Madhu's `steering.audit.adaptive_subspace` wrapped by [joint_control.py](../robomimic_repro/joint_control.py) |
| Local affine fit, checked SciPy DARE, signed controllability options and rollout selection | April's [activation_control.py](../robomimic_repro/activation_control.py) |
| Paired execution and cost logs | [compare_steering.py](../robomimic_repro/compare_steering.py) |
| OpenVLA preprocessing, selected FFN inputs, height control and LIBERO replay | April's [pilot](../openvla_repro/activation_control_pilot.py) with the same adaptive probe and controller helpers |

## Reproduce the CPU comparison

Run from this checkout in a Python 3.10 environment with Git available. Use a new output directory each time.

```bash
python -m pip install -r requirements-joint.txt
python -m pytest -q
python -m steering train-mini --output checkpoints/mini.pt
python robomimic_repro/compare_steering.py --output results/paired-toy \
  --initial-ids 0 1 --seeds 7 19 31 43 55 67 79 91 103 115
python robomimic_repro/compare_steering.py --output results/paired-mini \
  --checkpoint checkpoints/mini.pt \
  --initial-ids 0 1 --seeds 7 19 31 43 55 67 79 91 103 115
```

Omit the seed and initial-ID flags for a six-pair smoke test per policy. The external package also retains its own CLI (`python -m steering --help`). The existing standalone demos still use the base requirements.

## Paired measurements

Both policies drive the same 2D point robot. Toy is a hand-designed visual policy. Mini is a small neural policy trained on 4,096 synthetic examples for 30 epochs and frozen for steering. Its held-out action RMSE was 0.04308. Neither policy uses OpenVLA weights.

Each column covers two targets, ten noise seeds and two starting positions, with at most 25 actions per episode. Success means reaching a position within 0.20 of the goal. Seed, initial state and goal match across methods. All 400 episodes completed with unchanged policy fingerprints and zero fallback steps.

| Method | Toy successes | Toy calls/episode | Mini successes | Mini calls/episode |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0/40 | 25 | 20/40 | 20.7 |
| LQR | 40/40 | 1,099.6 | 40/40 | 790.3 |
| Combined | 39/40 | 4,519.1 | 40/40 | 2,181.6 |
| Fixed | 40/40 | 1,330.2 | 40/40 | 724.3 |
| Joint | 40/40 | 1,522.2 | 40/40 | 964.4 |

- **Baseline, LQR and Combined** call the partner's original episode runner. LQR compares feedback with zero intervention. Combined also tries principal, hybrid and finite-horizon candidates.
- **Fixed and Joint** share April's controller and the same six-candidate search when two modes are available. Fixed uses April's forward Gram with numerical null directions removed. Joint uses Madhu's symmetric SVD probe with retries. Both fit on ten branches and validate on three additional branches from the same snapshot. These are local diagnostics. The GPU pilot separately holds out an entire calibration episode.
- All steering runs use up to two response directions, a five-step horizon, an L2 intervention radius of 1.5 and a refit every four actions. The cap is 1,000 planning calls per decision plus one committed call. Actual costs differ. Counts include probing, fitting, candidate rollouts and execution. No equal-cost performance claim follows from this table.

All 353 Joint fits detected a response on the first scale. Central probing alone takes two calls per coordinate and observation. Forward probing shares one baseline across coordinates. Joint therefore used 14.4% more queries than Fixed on Toy and 33.1% more on Mini. A separate quantized CPU test produced zero response at magnitude 1 and one valid direction at magnitude 2. That test exercises the retry logic. It cannot establish why the 7B run failed.

[Measured returns and costs](paired-results.csv) are also available. Each run writes a manifest with source hashes, episode CSV, JSONL traces, summary and plots. The methods share process seeds and targets across trials, so the aggregate success fractions are descriptive.

## OpenVLA diagnostic

Start from the [prepared OpenVLA environment](../openvla_repro/ACTIVATION_CONTROL.md#runtime-prerequisites) and its PYTHONPATH and simulator settings. Install only the partner package in that environment to preserve the GPU dependency pins.

```bash
"$OPENVLA_WORK/env/bin/python" -m pip install --no-deps \
  "git+https://github.com/MadhumithaThota/vla-activation-steering.git@52301eb27e36244530c67cf7e3662b4b4b76707c"
"$OPENVLA_WORK/env/bin/python" openvla_repro/activation_control_pilot.py \
  --work "$OPENVLA_WORK" --output "$OPENVLA_WORK/results/probe-adaptive" \
  --adaptive-probes --probe-only --query-budget 250
```

The diagnostic preserves the ten published FFN coefficients and all-token intervention. It verifies zero-delta agreement, then probes normalized seven-dimensional actions before environment gripper conversion. For four observations, each central pass costs 80 queries. With four observation steps and two zero checks, the maximum is 246. The first responsive scale among 1, 2 and 4 wins. If only one direction is observable, subsequent fitting uses one control input. All-zero responses stop the run with the attempted magnitudes and response norms in `summary.json`.

A successful diagnostic writes `response.npz` and sets `status` to `probe_only_completed`. Check the effective rank, retained energy and query count. For a full run, use a fresh output directory, keep `--adaptive-probes`, omit `--probe-only` and use the default 600-query cap. The pilot repeats probing and applies the existing held-out dynamics checks before evaluation. Omitting both flags preserves the original fixed-forward protocol. A timeout ends a rollout without awarding success.

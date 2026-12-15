# VLA Steering

Activation steering for frozen robot policies, combining principal response subspaces, local dynamics identification, LQR, and simulator lookahead.

This repository contains an independent research prototype of the following loop:

1. Intervene on selected hidden activations without updating policy weights.
2. Probe decoded-action responses and retain a small control subspace.
3. Fit a local affine model, `x_next = A x + B u + c`.
4. Construct multi-step controllability options and a quadratic tracking controller.
5. Compare candidate controls from the same simulator state, execute the selected first control, and replan.

## Current status

**Paired experiments with Madhumitha Thota's framework** are available in
[Joint steering](docs/paired-steering.md). The optional integration uses
adaptive response probes with this repository's control and replay code.
It includes a [400-episode synthetic comparison](docs/paired-results.csv)
and a probe-only OpenVLA diagnostic. The new GPU path has not been run on the 7B checkpoint.

| Component | Status |
| --- | --- |
| PSS response geometry, activation hooks, dynamics fitting, controllability options, LQR, rollout selection | Implemented; CPU tests pass |
| Synthetic frozen-policy demo | Runs on CPU without weights or MuJoCo |
| RoboMimic adapter | Short real-simulator execution check completed; no performance advantage established |
| OpenVLA/LIBERO adapter | Implemented; the recorded GPU pilot stopped during PSS response construction after 50 model queries |

The OpenVLA failure is `ValueError: Invalid or zero response Gram matrix`. Its dynamics identification, LQR comparison, and combined-controller evaluation have not completed. The current code is an experimental starting point, not a completed VLA benchmark or a reproduction of either paper's reported success rates. See [validation notes](docs/validation.md).

## Quick start: CPU demo and tests

Use Python 3.10 in a dedicated environment:

```bash
git clone https://github.com/April-48/VLA-Steering.git
cd VLA-Steering
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python robomimic_repro/demo_activation_control.py --output results/cpu-demo
```

The base tests run without the optional framework. Install `requirements-joint.txt` to enable the paired tests as well. The demo writes `model.npz` and `summary.json`, including held-out prediction error, Riccati diagnostics, trajectories, candidate rewards, and a frozen-weight check. Its returns are synthetic control results.

## Code map

| File | Purpose |
| --- | --- |
| [`robomimic_repro/activation_control.py`](robomimic_repro/activation_control.py) | Affine identification, controllability options, DARE/LQR, finite-horizon tracking, branching selection, generic activation hook |
| [`robomimic_repro/pss.py`](robomimic_repro/pss.py) | Forward finite differences, response Gram decomposition, subspace selection and noise reconstruction |
| [`robomimic_repro/demo_activation_control.py`](robomimic_repro/demo_activation_control.py) | Synthetic end-to-end CPU example |
| [`robomimic_repro/activation_smoke.py`](robomimic_repro/activation_smoke.py) | Bounded RoboMimic execution check |
| [`openvla_repro/activation_steering.py`](openvla_repro/activation_steering.py) | OpenVLA FFN coefficient interventions, neuron audit and height PID |
| [`openvla_repro/activation_control_pilot.py`](openvla_repro/activation_control_pilot.py) | OpenVLA/LIBERO probing, identification and paired lookahead pilot |

The directory names retain the original adapter layout. This repository contains the steering prototype and supporting adapters; historical baseline evaluation, latency experiments, and full PSS/SAC training campaigns are separate projects.

## Simulator and GPU setup

- [RoboMimic setup and assumptions](robomimic_repro/ACTIVATION_CONTROL.md)
- [OpenVLA setup and assumptions](openvla_repro/ACTIVATION_CONTROL.md)
- [Control formulation and dimensions](docs/algorithm.md)

The CPU dependencies are sufficient for the tests and synthetic demo. Real simulations additionally require their upstream code, simulator packages, checkpoints, and normalization assets. OpenVLA uses its own pinned GPU environment. Configure these runtimes using the adapter guides.

## References

- [Principal Steering Subspaces for Online Adaptation of Frozen Generative Robot Policies](https://arxiv.org/abs/2609.33765)
- [Closed-Loop Neural Activation Control in Vision-Language-Action Models (CTRL-STEER)](https://arxiv.org/abs/2606.00269)
- [Mechanistic steering: published neuron-cluster configuration](https://github.com/Physical-AI-Safety-Institute/mechanistic-steering-vlas/blob/main/openvla/libero_experiments/configs/interventions/dictionaries.yaml)

The LQR/lookahead combination is an independent extension. CTRL-STEER's full neuron-selection procedure and PPO training are not reproduced here. Dependency and attribution details are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

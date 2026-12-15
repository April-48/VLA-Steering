# OpenVLA activation + PSS + LQR pilot

The pilot connects selected OpenVLA FFN neuron coefficients to response probing, affine height dynamics, LQR and LIBERO lookahead. The recorded GPU run stopped during response-subspace construction; see [validation status](../docs/validation.md).

For the optional integration, see [adaptive probes](../docs/paired-steering.md#openvla-diagnostic). The default remains fixed forward probing. The script and Slurm wrapper accept `--adaptive-probes` and `--probe-only`. The updated evaluator uses the environment's success signal for the bonus and records termination separately from success.

## Runtime prerequisites

Use a separate, working Linux/CUDA OpenVLA runtime with its upstream `experiments` package, LIBERO, model dependencies, simulator backend and checkpoint already prepared. The recorded run used PyTorch `2.2.0+cu121`, NumPy `1.26.4` and TensorFlow `2.15.0`. The root CPU-demo requirements are not the dependency lock for that GPU runtime.

Set `OPENVLA_WORK` to that runtime directory. Expected layout:

```text
OPENVLA_WORK/
  env/                         # dedicated OpenVLA environment
  openvla/                     # upstream OpenVLA checkout, including experiments/
  LIBERO/                      # upstream LIBERO checkout
  libero_config/               # valid LIBERO configuration
  results/checkpoints.json     # pinned local checkpoint manifest
```

`checkpoints.json` maps suite names to local directories, for example:

```json
{
  "libero_spatial": {
    "repo": "openvla/openvla-7b-finetuned-libero-spatial",
    "revision": "962318cec55ac10993ff0f5f43eda9a270b4c873",
    "path": "/absolute/path/to/local/checkpoint"
  }
}
```

The pilot requires an existing local checkpoint and the suite's normalization statistics. It does not silently download a different model. Upstream runtimes and weights are external dependencies; they are not bundled here.

## Run

From the repository root, using the GPU runtime's Python:

```bash
export OPENVLA_WORK=/absolute/path/to/openvla_runtime
export PYTHONPATH="$PWD/openvla_repro:$PWD/robomimic_repro:$OPENVLA_WORK/openvla:$OPENVLA_WORK/LIBERO"
export LIBERO_CONFIG_PATH="$OPENVLA_WORK/libero_config"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TOKENIZERS_PARALLELISM=false
"$OPENVLA_WORK/env/bin/python" openvla_repro/activation_control_pilot.py \
  --work "$OPENVLA_WORK" \
  --output "$OPENVLA_WORK/results/activation-pilot"
```

Use a new output directory. The portable Slurm example `activation_control_pilot.sbatch` accepts `VLA_STEERING_ROOT`, `OPENVLA_WORK` and optionally `OPENVLA_ENV`. Supply the cluster's account and QoS in the `sbatch` command.

## Intervention and pilot scope

- `activation_steering.py` hooks the input of selected LLaMA FFN `down_proj` modules. `replace` assigns coefficients; `add` adds low-dimensional deltas. Hooks affect all token positions at every invocation and are removed after each query. Model weights remain frozen.
- The candidate neuron list is the published predecessor paper's `up_10` cluster, with its Git blob SHA recorded in code. This is not a reproduction of CTRL-STEER's all-layer k-NN search/manual filtering or unpublished exact neuron selection.
- Forward probes measure normalized decoded seven-dimensional actions. Two response coordinates are retained from ten coefficient deltas. Zero delta must exactly match the unsteered physical action.
- Quantized action outputs can yield zero finite-difference response. The pilot rejects a zero/invalid Gram rather than fabricating a subspace. The observed failure's specific cause still needs diagnosis.
- State is end-effector height in meters. Four independently initialized calibration episodes provide fitting data, with one held out. The model must pass a 1 cm RMSE gate, outperform the no-motion predictor and have measurable input response.
- DARE diagnostics check residual and unconstrained fitted-model stability. Affine feedforward feasibility and control clipping are recorded separately.
- Baseline, PID, LQR and combined selection share an evaluation initial state. PID uses coefficient replacement with gains `P=4, I=0.5, D=1` and output `[0,20]`; the hybrid uses additive PSS coordinates bounded to `+/-5`.
- The prototype target is twice the post-warm-up initial height and may be physically unreachable. Reward is negative squared height error plus a task-success term. These are explicit design choices for the hybrid, not the paper's complete objective or benchmark protocol.
- The default pilot uses task 0, one evaluation initial state and 20 executed steps per method after 20 warm-up steps, bounded to 600 model calls. Candidate lookahead costs additional calls and simulator transitions. There is no PPO training in this pilot.
- Branches reset the seed, official initial state and warm-up, then replay the executed physical-action prefix. Full MuJoCo state is verified before evaluating each candidate. Only the chosen first control is executed before replanning.

Outputs include configuration, source hashes, neuron audit, response spectrum, calibration data, fitted model diagnostics, candidate rewards, query costs and decoded method videos when those stages complete. A submitted job or successful model load does not imply that later stages completed.

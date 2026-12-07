# RoboMimic activation-control adapter

This adapter is a short engineering check for the control loop. It uses a frozen diffusion policy on low-dimensional RoboMimic observations. It is not a language-conditioned VLA experiment.

## CPU-only mathematical demo

From the repository root, install `requirements.txt`, then run:

```bash
python -m pytest -q
python robomimic_repro/demo_activation_control.py --output results/cpu-demo
```

No simulator, weights or GPU are needed for this path.

## Real simulator dependencies

Use a separate Linux/Python 3.10 environment. The adapter expects the pinned public DSRL tree, its customized Stable-Baselines3 package, public diffusion checkpoints and normalization files.

```bash
export WORK="$PWD/robomimic_repro"
mkdir -p "$WORK/vendor" "$WORK/results"
git clone https://github.com/ajwagen/dsrl.git "$WORK/vendor/dsrl"
git -C "$WORK/vendor/dsrl" checkout 8d21b9cf55459f022c0e769bca1343edd9d30e5a
git -C "$WORK/vendor/dsrl" submodule update --init --recursive
python -m pip install 'pip==24.3.1' 'setuptools==69.5.1' wheel
python -m pip install -r "$WORK/requirements.txt" 'scipy==1.13.1'
python -m pip install --no-deps -e "$WORK/vendor/dsrl/stable-baselines3"
python "$WORK/compat.py"
python "$WORK/prepare_assets.py"
```

`compat.py` modifies the installed pinned robomimic package's legacy exception import and records hashes in `results/`; run it only in the dedicated simulator environment. `prepare_assets.py` downloads public checkpoints and processed datasets and records hashes. These preparation commands require network access and storage.

The runtime root is `WORK`, defaulting to this adapter directory. Expected assets are `assets/{task}/diffusion.pt` and `assets/{task}/normalization.npz`; the vendor tree is `vendor/dsrl/`. The small `protocol.json` supplies checkpoint epochs for the optional frozen flow decoder only.

## Run the bounded check

Choose the MuJoCo backend supported by the machine. For a GPU/EGL runtime:

```bash
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python robomimic_repro/activation_smoke.py --device cuda:0 --preflight
python robomimic_repro/activation_smoke.py --device cuda:0 --output "$WORK/results/activation-smoke"
```

The output directory must be new. `--device cpu` can be used in a CPU simulator environment with its own working OpenGL backend. CPU interface tests alone do not verify that backend.

The portable Slurm example is `activation_smoke.sbatch`. Supply your scheduler account/QoS on the `sbatch` command line and set `VLA_STEERING_ROOT`, `ROBOT_WORK`, and optionally `ROBOT_ENV`.

## Explicit assumptions

- State is the full normalized observed RoboMimic state, rather than VLA hidden activations.
- The actuator intervenes in `network.mlp_mean.layers.1` at every denoising invocation. Initial diffusion noise is fixed to zero and query determinism is checked.
- A seeded 16-dimensional hidden subspace is probed, retaining four response directions; the full hidden layer is not exhaustively probed.
- Six calibration episode seeds fit `A/B/c`; two held-out seeds test prediction. Gates check RMSE, the no-motion predictor and measurable `B`.
- The default reference is a state reached by the unmodified policy on another seed. It is an engineering reference, not a language-derived task goal. `--target-json` accepts a complete normalized state vector.
- The default controller is explicitly finite-horizon quadratic tracking. `--lqr dare` requests algebraic Riccati tracking and fails if its equilibrium/stability checks fail.
- Candidate branching resets the seed and replays the complete physical-action prefix. Both observation and full MuJoCo state are compared before rollout.
- The default evaluation has two seeds, three chunk decisions per method and two-chunk lookahead. Each chunk executes four low-level actions. These are short execution checks, not success-rate benchmarks.

See [validation status](../docs/validation.md) and the separate [OpenVLA adapter](../openvla_repro/ACTIVATION_CONTROL.md).

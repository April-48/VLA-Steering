#!/bin/bash
#SBATCH --job-name=vla-steering-robot
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00

set -euo pipefail
: "${VLA_STEERING_ROOT:?Set the absolute VLA-Steering checkout path}"
export WORK=${ROBOT_WORK:-$VLA_STEERING_ROOT/robomimic_repro}
robot_env=${ROBOT_ENV:-$WORK/env}
export PATH="$robot_env/bin:$PATH"
export PYTHONPATH="$VLA_STEERING_ROOT/robomimic_repro:$WORK/vendor/dsrl/dppo:$WORK/vendor/dsrl${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$WORK/results"
cd "$VLA_STEERING_ROOT"
python -m pytest -q robomimic_repro/test_activation_control.py robomimic_repro/test_pss.py
python robomimic_repro/activation_smoke.py --preflight
srun --unbuffered python -u robomimic_repro/activation_smoke.py \
  --output "$WORK/results/activation_smoke_${SLURM_JOB_ID}"

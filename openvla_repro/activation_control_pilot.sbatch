#!/bin/bash
#SBATCH --job-name=vla-steering-pilot
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:20:00

set -euo pipefail
: "${VLA_STEERING_ROOT:?Set the absolute VLA-Steering checkout path}"
: "${OPENVLA_WORK:?Set the prepared OpenVLA runtime directory}"
openvla_env=${OPENVLA_ENV:-$OPENVLA_WORK/env}
export PATH="$openvla_env/bin:$PATH"
export PYTHONPATH="$VLA_STEERING_ROOT/openvla_repro:$VLA_STEERING_ROOT/robomimic_repro:$OPENVLA_WORK/openvla:$OPENVLA_WORK/LIBERO${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$openvla_env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HOME=${HF_HOME:-$OPENVLA_WORK/hf_cache}
export LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH:-$OPENVLA_WORK/libero_config}
export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
export TOKENIZERS_PARALLELISM=false TF_FORCE_GPU_ALLOW_GROWTH=true
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$OPENVLA_WORK/results"
cd "$VLA_STEERING_ROOT"
nvidia-smi
python -m pytest -q
srun --unbuffered python -u openvla_repro/activation_control_pilot.py \
  --work "$OPENVLA_WORK" --output "$OPENVLA_WORK/results/activation_lqr_${SLURM_JOB_ID}" "$@"

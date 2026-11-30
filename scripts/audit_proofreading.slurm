#!/bin/bash
#SBATCH --job-name=proofread-audit
#SBATCH --partition=preempt
#SBATCH --account=pni
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:3090:1
#SBATCH --exclude=sarekl15-3,sarekl15-6,sarekl16-4,sarekl15-8,sarekl16-2,sarekl15-5
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/kp0374/ngllib-agent/slurm_outputs/proofread-audit-%j.out

# Proofreading speed audit + full ngllib test suite, run from a checkout of the
# `proofreading` branch (NGLLIB) with the agent venv; PYTHONPATH puts that
# checkout's src ahead of the venv's editable main install.
set -eu
NGLLIB=${NGLLIB:-/scratch/kp0374/wt/ngllib-proofreading}
cd /scratch/kp0374/ngllib-agent
export PYTHONUNBUFFERED=1 PYTHONPATH=$NGLLIB/src
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
.venv/bin/python -c "import ngllib; print('ngllib from', ngllib.__file__)"
.venv/bin/python -m pytest -q -p no:cacheprovider "$NGLLIB/tests" 2>&1 | tail -25
.venv/bin/python "$NGLLIB/scripts/audit_proofreading.py" --out "$NGLLIB/audit_${SLURM_JOB_ID}.json"

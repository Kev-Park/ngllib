#!/bin/bash
#SBATCH --job-name=local-check
#SBATCH --partition=preempt
#SBATCH --account=pni
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:3090:1
#SBATCH --exclude=sarekl15-3,sarekl15-6,sarekl16-4,sarekl15-8,sarekl16-2,sarekl15-5
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/kp0374/ngllib-agent/slurm_outputs/local-check-%j.out

# Local-flip pilot check (scripts/check_local_flips.py) + ngllib tests, from the
# search-env checkout (NGLLIB) with the agent venv. SAREK header (vulkan-good
# 3090 pool); on spock use the `all` partition / gpu:1 / spockmk2-22 exclude.
set -eu
NGLLIB=${NGLLIB:-/scratch/kp0374/wt/ngllib-search-env}
PILOT=${PILOT:-/scratch/kp0374/search_bank_v630_sv3d/local_pilot}
cd /scratch/kp0374/ngllib-agent
export PYTHONUNBUFFERED=1 PYTHONPATH=$NGLLIB/src
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
.venv/bin/python -m pytest -q -p no:cacheprovider "$NGLLIB/tests" 2>&1 | tail -4
.venv/bin/python "$NGLLIB/scripts/check_local_flips.py" ${ARGS:---pilot $PILOT} --out-dir "$NGLLIB/local_check_${SLURM_JOB_ID}"

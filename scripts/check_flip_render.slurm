#!/bin/bash
#SBATCH --job-name=flip-render
#SBATCH --partition=all
#SBATCH --account=pni
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --exclude=spockmk2-22-[01-06]
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/kp0374/ngllib-agent/slurm_outputs/flip-render-%j.out

# Simulator render check of the error/fixed flip + full ngllib test suite, from
# the search-env checkout (NGLLIB) with the agent venv. SPOCK header
# (spockmk2-22 is Mesa-only); on sarek use the preempt/3090 header.
set -eu
NGLLIB=${NGLLIB:-/scratch/kp0374/wt/ngllib-search-env}
BANK=${BANK:-/scratch/kp0374/search_bank_v630_sv3d}
TABLES=${TABLES:-$BANK/flip_tables_units}
cd /scratch/kp0374/ngllib-agent
export PYTHONUNBUFFERED=1 PYTHONPATH=$NGLLIB/src
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
.venv/bin/python -m pytest -q -p no:cacheprovider "$NGLLIB/tests" 2>&1 | tail -6
.venv/bin/python "$NGLLIB/scripts/check_flip_render.py" --bank "$BANK" --tables "$TABLES" \
  --out-dir "$NGLLIB/flip_render_${SLURM_JOB_ID}"

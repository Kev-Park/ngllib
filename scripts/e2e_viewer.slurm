#!/bin/bash
#SBATCH --job-name=viewer-e2e
#SBATCH --partition=preempt
#SBATCH --account=pni
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:3090:1
#SBATCH --exclude=sarekl15-3,sarekl15-6,sarekl16-4,sarekl15-8,sarekl16-2,sarekl15-5
#SBATCH --time=00:40:00

# End-to-end browser test of the proofreading viewer (scripts/e2e_viewer.py).
# Submit with explicit -o/-e (an --output set in here has died at start).
set -u
NGLLIB=${NGLLIB:-/scratch/kp0374/wt/ngllib-proofreading}
OUT=$NGLLIB/e2e_${SLURM_JOB_ID}
cd /scratch/kp0374/ngllib-agent
export PYTHONUNBUFFERED=1
echo "== branch $(git -C $NGLLIB log --oneline -1) on $(hostname)"
PYTHONPATH=$NGLLIB/src .venv/bin/python "$NGLLIB/scripts/e2e_viewer.py" --out "$OUT" ${E2E_ARGS:-} 2>&1 \
  | grep -v -E "UserWarning"

#!/bin/bash
#SBATCH --job-name=proofread-validate
#SBATCH --partition=preempt
#SBATCH --account=pni
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:3090:1
#SBATCH --exclude=sarekl15-3,sarekl15-6,sarekl16-4,sarekl15-8,sarekl16-2,sarekl15-5
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/kp0374/ngllib-agent/slurm_outputs/proofread-validate-%j.out

# Full validation of the `proofreading` branch (NGLLIB) before UI work:
#   1. the whole ngllib test suite;
#   2. training-path regression: default-simulator frames, main (MAIN) vs branch, bit for bit;
#   3. live behaviour on public data, plus Sandbox writes (FlyWire's practice dataset).
set -u
NGLLIB=${NGLLIB:-/scratch/kp0374/wt/ngllib-proofreading}
MAIN=${MAIN:-/scratch/kp0374/ngllib}
OUT=$NGLLIB/validation_${SLURM_JOB_ID}
mkdir -p "$OUT"
cd /scratch/kp0374/ngllib-agent
export PYTHONUNBUFFERED=1
PY=.venv/bin/python
echo "== branch $(git -C $NGLLIB log --oneline -1) | main $(git -C $MAIN log --oneline -1)"
echo "== 1. test suite"
PYTHONPATH=$NGLLIB/src $PY -m pytest -q -p no:cacheprovider "$NGLLIB/tests" 2>&1 | tail -8
echo "== 2. training-path regression"
PYTHONPATH=$MAIN/src $PY "$NGLLIB/scripts/frames_regression.py" render --out "$OUT/main.npz"
PYTHONPATH=$NGLLIB/src $PY "$NGLLIB/scripts/frames_regression.py" render --out "$OUT/branch.npz"
$PY "$NGLLIB/scripts/frames_regression.py" compare "$OUT/main.npz" "$OUT/branch.npz"
echo "== 3. live validation"
PYTHONPATH=$NGLLIB/src $PY "$NGLLIB/scripts/validate_proofreading.py" --sandbox --out "$OUT/validation.json" 2>&1 \
  | grep -v -E "UserWarning|renderer = Simulator"

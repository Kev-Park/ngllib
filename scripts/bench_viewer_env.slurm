#!/bin/bash
#SBATCH --job-name=viewer-bench
#SBATCH --partition=preempt
#SBATCH --account=pni
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --gres=gpu:3090:1
#SBATCH --exclude=sarekl15-3,sarekl15-6,sarekl16-4,sarekl15-8,sarekl16-2,sarekl15-5
#SBATCH --time=00:45:00

# The proofreading viewer engine as an RL environment: steps per second of
# scripts/bench_viewer_env.py, one environment and many per node. Submit with
# explicit -o/-e. BENCH_ARGS runs one configuration instead of the series.
set -u
NGLLIB=${NGLLIB:-/scratch/kp0374/wt/ngllib-proofreading}
cd /scratch/kp0374/ngllib-agent
export PYTHONUNBUFFERED=1
PY=.venv/bin/python
echo "== $(git -C $NGLLIB log --oneline -1) on $(hostname), $(nproc) cpus"
bench() {
  echo "== bench $*"
  PYTHONPATH=$NGLLIB/src $PY "$NGLLIB/scripts/bench_viewer_env.py" "$@" 2>&1 | grep -E "^RESULT|failed|Error|Traceback" | cut -c1-3000
}
if [ -n "${BENCH_ARGS:-}" ]; then
  bench $BENCH_ARGS
  exit 0
fi
BANK=/tmp/viewer_bank_$SLURM_JOB_ID.json
bench --build-bank $BANK --bank-size 40
bench --bank $BANK --episodes 6 --wait
bench --bank $BANK --episodes 6 --wait --ahead
bench --bank $BANK --episodes 6 --ahead
bench --bank $BANK --procs 16 --fetch-workers 2 --episodes 6 --wait --ahead
bench --bank $BANK --procs 32 --fetch-workers 2 --episodes 6 --wait --ahead
bench --bank $BANK --procs 32 --fetch-workers 2 --episodes 6 --ahead

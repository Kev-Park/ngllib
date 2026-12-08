#!/bin/bash
#SBATCH --job-name=flip-vis
#SBATCH --partition=preempt
#SBATCH --account=pni
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/kp0374/ngllib-agent/slurm_outputs/flip-vis-%A_%a.out

# Per-site 2D visibility at training resolution (scripts/measure_flip_visibility.py).
#   sbatch --export=ALL,PHASE=eval --array=0-3 scripts/measure_flip_visibility.slurm
#   gate-rejected sites: --export=ALL,PHASE=eval,TAG=_fail,EXTRA="--which fail --table <B>/eval.npz"
#   every site, no gate needed: --export=ALL,B=<bank>,PHASE=eval,TABLE=eval.npz,WHICH=all
#   sv bank, gate in the same pass: ...,SITES=sv_sites.parquet,EXTRA="--gate-cols --sv-url <sv layer>"
# Preemptible: checkpoints every 1000 sites and resumes; a finished shard is skipped.
# ~0.5 sites/s per job: shard (array task k of the array size) and merge
# vis_<phase>_*.parquet afterwards. Without --array: one job, vis_<phase>.parquet.
set -eu
NG=/scratch/kp0374/wt/ngllib-search-env
B=${B:-/scratch/kp0374/search_bank_v630_sv3d/local_bank}
PHASE=${PHASE:-eval}
TABLE=${TABLE:-${PHASE}_gated.npz}
WHICH=${WHICH:-pass}
GATE=""
[ "$WHICH" = all ] || GATE="--gate $B/gate_${PHASE}.parquet"
# NSHARD: the full shard count when resubmitting only some indices (--array=3,17,...)
SHARD=""
[ -n "${SLURM_ARRAY_TASK_ID:-}" ] && SHARD="--shard $SLURM_ARRAY_TASK_ID/${NSHARD:-$SLURM_ARRAY_TASK_COUNT}"
OUTF="$B/vis_${PHASE}${TAG:-}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}.parquet"
if [ -f "$OUTF" ]; then echo "done already: $OUTF"; exit 0; fi
export PYTHONUNBUFFERED=1 PYTHONPATH=$NG/src
/scratch/kp0374/ngllib-agent/.venv/bin/python "$NG/scripts/measure_flip_visibility.py" \
  --table "$B/$TABLE" --sites "$B/${SITES:-local_sites.parquet}" $GATE --which "$WHICH" \
  --phase "$PHASE" --workers 32 ${EXTRA:-} $SHARD \
  --out "$OUTF"

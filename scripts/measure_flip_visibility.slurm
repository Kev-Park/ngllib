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
#SBATCH --output=/scratch/kp0374/ngllib-agent/slurm_outputs/flip-vis-%j.out

# Per-site 2D visibility at training resolution (scripts/measure_flip_visibility.py).
#   sbatch --export=ALL,PHASE=eval scripts/measure_flip_visibility.slurm
set -eu
NG=/scratch/kp0374/wt/ngllib-search-env
B=/scratch/kp0374/search_bank_v630_sv3d/local_bank
PHASE=${PHASE:-eval}
export PYTHONUNBUFFERED=1 PYTHONPATH=$NG/src
/scratch/kp0374/ngllib-agent/.venv/bin/python "$NG/scripts/measure_flip_visibility.py" \
  --table "$B/${PHASE}_gated.npz" --sites "$B/local_sites.parquet" --gate "$B/gate_${PHASE}.parquet" \
  --phase "$PHASE" --out "$B/vis_${PHASE}.parquet" --workers 32 ${EXTRA:-}

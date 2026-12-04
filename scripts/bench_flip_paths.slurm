#!/bin/bash
#SBATCH --job-name=flip-bench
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
#SBATCH --output=/scratch/kp0374/ngllib-agent/slurm_outputs/flip-bench-%j.out

# Flip-renderer base benchmark (scripts/bench_flip_paths.py), run from the
# search-env checkout (NGLLIB) with the agent venv; PYTHONPATH puts that
# checkout's src ahead of the venv's editable main install. Written for SPOCK
# (spockmk2-22 is Mesa-only: SwiftShader rendering, excluded); on sarek use the
# preempt/3090 header from audit_proofreading.slurm.
set -eu
NGLLIB=${NGLLIB:-/scratch/kp0374/wt/ngllib-search-env}
BANK=${BANK:-/scratch/kp0374/search_bank_v630_sv3d}
cd /scratch/kp0374/ngllib-agent
export PYTHONUNBUFFERED=1 PYTHONPATH=$NGLLIB/src
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
.venv/bin/python -c "import ngllib; print('ngllib from', ngllib.__file__)"
.venv/bin/python "$NGLLIB/scripts/bench_flip_paths.py" --bank "$BANK" --paths "${PATHS:-static_m783,static_m630,live}" --out "$NGLLIB/flip_bench_${SLURM_JOB_ID}.json"

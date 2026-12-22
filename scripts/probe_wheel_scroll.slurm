#!/bin/bash
#SBATCH --job-name=wheel-scroll
#SBATCH --partition=preempt
#SBATCH --account=pni
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --exclude=sarekl15-3,sarekl15-6,sarekl16-4,sarekl15-8,sarekl16-2,sarekl15-5
#SBATCH --time=00:25:00
#SBATCH --output=/scratch/kp0374/ngllib-agent/slurm_outputs/wheel-scroll-%j.out
# Wheel-scroll gate: unit tests, then probe_wheel_scroll.py semantics and parity at
# wheel_notches 1 and 4 (WHEEL_MODES=viewers adds the cross-deployment comparison).
# NGLLIB selects the checkout under test (default: the production checkout).
set -uo pipefail
ROOT=/scratch/kp0374
NGLLIB=${NGLLIB:-$ROOT/ngllib}
PY="$ROOT/ngllib-agent/.venv/bin/python"
export PYTHONPATH="$NGLLIB/src"
export PYTHONUNBUFFERED=1
OUT=$ROOT/wheel_scroll_probe_$SLURM_JOB_ID
mkdir -p "$OUT"
echo "WHEEL node=$(hostname) ngllib=$NGLLIB rev=$(git -C "$NGLLIB" rev-parse --short HEAD) out=$OUT"
"$PY" -c "import ngllib, sys; print('ngllib from', ngllib.__file__); sys.exit('$NGLLIB' not in ngllib.__file__)" || exit 1
"$PY" -m pytest "$NGLLIB/tests" -q > "$OUT/tests.log" 2>&1 || { tail -60 "$OUT/tests.log"; echo TESTS-FAILED; exit 1; }
tail -3 "$OUT/tests.log"
echo TESTS-OK
# WHEEL_MODES picks probe modes; "parity:N" runs parity with wheel_notches=N.
for spec in ${WHEEL_MODES:-semantics parity:1 parity:4}; do
  mode=${spec%%:*}; notches=${spec#*:}; [ "$notches" = "$spec" ] && notches=1
  "$PY" "$NGLLIB/scripts/probe_wheel_scroll.py" "$mode" --notches "$notches" --out "$OUT/$mode-$notches" || echo "${mode^^}-$notches-FAILED"
done
echo WHEEL-DONE

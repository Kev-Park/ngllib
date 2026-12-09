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
#SBATCH --time=00:50:00

# Proofreading viewer validation: unit tests + full suite, training-path frame
# regression against main (the shared renderer changed), then the end-to-end
# browser test (scripts/e2e_viewer.py). Submit with explicit -o/-e (an
# --output set in here has died at start). E2E_ONLY=1 skips the first two;
# E2E_NOGL=1 tests without OpenGL; PROFILE=1 runs scripts/profile_viewer.py instead of the browser test.
set -u
NGLLIB=${NGLLIB:-/scratch/kp0374/wt/ngllib-proofreading}
MAIN=${MAIN:-/scratch/kp0374/ngllib}
OUT=$NGLLIB/e2e_${SLURM_JOB_ID}
mkdir -p "$OUT"
cd /scratch/kp0374/ngllib-agent
export PYTHONUNBUFFERED=1
PY=.venv/bin/python
echo "== branch $(git -C $NGLLIB log --oneline -1) | main $(git -C $MAIN log --oneline -1) on $(hostname)"
if [ -z "${E2E_ONLY:-}" ]; then
  echo "== test suite"
  PYTHONPATH=$NGLLIB/src $PY -m pytest -q -p no:cacheprovider "$NGLLIB/tests" 2>&1 | tail -6
  echo "== training-path regression"
  PYTHONPATH=$MAIN/src $PY "$NGLLIB/scripts/frames_regression.py" render --out "$OUT/main.npz" 2>&1 | grep -v UserWarning | tail -2
  PYTHONPATH=$NGLLIB/src $PY "$NGLLIB/scripts/frames_regression.py" render --out "$OUT/branch.npz" 2>&1 | grep -v UserWarning | tail -2
  $PY "$NGLLIB/scripts/frames_regression.py" compare "$OUT/main.npz" "$OUT/branch.npz"
fi
if [ -n "${E2E_MESA:-}" ]; then
  # A machine without an NVIDIA driver: Mesa's software EGL (llvmpipe).
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  unset CUDA_VISIBLE_DEVICES
fi
if [ -n "${E2E_NOGL:-}" ]; then
  # No OpenGL 3.3 at all (a VM or Remote Desktop): 2D only.
  export NGL_GL_BACKEND=none
fi
if [ -n "${PROFILE:-}" ]; then
  echo "== engine profile"
  PYTHONPATH=$NGLLIB/src $PY "$NGLLIB/scripts/profile_viewer.py" 2>&1 | grep -v -E "UserWarning|placeholder"
  exit 0
fi
echo "== end-to-end"
PYTHONPATH=$NGLLIB/src $PY "$NGLLIB/scripts/e2e_viewer.py" --out "$OUT" ${E2E_ARGS:-} 2>&1 \
  | grep -v -E "UserWarning|placeholder"

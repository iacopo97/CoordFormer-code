# Sourced by the launchers. Override PYTHON / GPUS / PORT from the environment if needed.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON=${PYTHON:-python}   # the active env (conda activate CF, see README)
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export NUMPY_MADVISE_HUGEPAGE=0          # avoid hugepage-compaction stalls in big numpy allocations
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
cd "$ROOT"

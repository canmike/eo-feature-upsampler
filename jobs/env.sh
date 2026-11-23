# Source before running anything (pytest, scripts, jobs):  source jobs/env.sh
# Activates the uv venv and points every cache at the repo's gitignored folders.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PROJECT_ROOT

source "$PROJECT_ROOT/.venv/bin/activate"

export UV_CACHE_DIR=/p/project1/hai_1367/hucko2/.uv/cache
export UV_PYTHON_INSTALL_DIR=/p/project1/hai_1367/hucko2/.uv/python
export HF_HOME=/p/project1/hai_1367/hucko2/.cache/huggingface
export TORCH_HOME="$PROJECT_ROOT/weights/torch"
export XDG_CACHE_HOME="$PROJECT_ROOT/cache/xdg"
export MPLCONFIGDIR="$PROJECT_ROOT/cache/matplotlib"
export WANDB_MODE=disabled
export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

# Compute nodes have no internet: everything must already be in the caches.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
fi

# Login node: be a good citizen with CPU threads (jobs set their own).
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
fi

cd "$PROJECT_ROOT" || return 1

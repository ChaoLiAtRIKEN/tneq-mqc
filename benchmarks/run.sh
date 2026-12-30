#!/bin/bash
#SBATCH --export=NIL
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:25:00
#SBATCH --mem=6G
#SBATCH --output=runs/%x-%j.out
#SBATCH --error=runs/%x-%j.err
set -euo pipefail
stage=${1:?Pass a benchmark stage}
interpreter=${2:?Pass an absolute Python executable path}
out=${3:-runs}
extra=${4:-}
mkdir -p "$out"
scratch=$(mktemp -d)
# Start Python with only the library paths and GPU allocation needed for this run.
allowed=()
if [[ -v CUDA_VISIBLE_DEVICES ]]; then
    allowed+=("CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES")
fi
/usr/bin/env -i HOME="$scratch" PATH=/usr/bin:/bin LANG=C.UTF-8 \
    PYTHONPATH="$PWD/src${extra:+:$extra}" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    "${allowed[@]}" "$interpreter" benchmarks/run.py "$stage" "$out"
rmdir "$scratch" 2>/dev/null || true

#!/usr/bin/env bash
# Submit this script from a new private directory with paths.yml.
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Submit via Slurm}"
repo=$(realpath "$1")
expected=$2
test "$(git -C "$repo" rev-parse HEAD)" = "$expected"
test -z "$(git -C "$repo" status --porcelain)"
test -r paths.yml
test ! -e products
export LC_TIME=C PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/mpl" XDG_CACHE_HOME="$PWD/cache" TMPDIR="$PWD/tmp"
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$TMPDIR"
echo "Job $SLURM_JOB_ID on $(hostname) at $expected"
Rscript --vanilla -e 'invisible(parse(file=commandArgs(TRUE)[1]))' "$repo/R/tpc.R"
python -m unittest discover -s "$repo/tests" -v
/usr/bin/time -v python -u "$repo/src/run.py" paths.yml --figures
test "$(git -C "$repo" rev-parse HEAD)" = "$expected"
test -z "$(git -C "$repo" status --porcelain)"
sha256sum products/*.pdf products/*.csv products/*.png products/*.json products/tpc/*.txt > checksums.sha256
sha256sum --check --quiet checksums.sha256
echo "PASS product checksums"

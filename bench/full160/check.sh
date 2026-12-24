#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
w=$(mktemp -d)
echo "Fresh output directory: $w"
cp ../binary-batch/{api.R,adapter.R,polychoric_matrix.c,polychoric_matrix.h} "$w/"
cp ../binary-batch/shared/{batch.c,binary.h} "$w/"
cp strict.R strict-compare.R run.R input.R "$w/"
cd "$w"
PKG_CFLAGS="-fopenmp -ffp-contract=off ${EXTRA_FLAGS:-}" PKG_LIBS="-fopenmp" R CMD SHLIB batch.c polychoric_matrix.c
Rscript strict-compare.R test
if [[ ${1:-test} == test ]]; then exit 0; fi
if [[ $1 == full ]]; then OMP_NUM_THREADS=16 Rscript run.R; fi
if [[ $1 == strict || $1 == full ]]; then OMP_NUM_THREADS=16 Rscript strict-compare.R; fi
if [[ $1 == gpu ]];then
  cp "$OLDPWD"/{eq.R,gpu-counts.R,hybrid.R,mixed.R,tune.R,profile.R,ordinal.R} .
  export OMP_NUM_THREADS=16
  for task in profile tune mixed hybrid ordinal;do
    Rscript "$task.R" >"$task.log"
  done
fi

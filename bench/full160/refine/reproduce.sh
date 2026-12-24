#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
w=$(mktemp -d)
echo "Fresh output directory: $w"
cp ../../binary-batch/{api.R,polychoric_matrix.c,polychoric_matrix.h} ../../binary-batch/shared/{batch.c,binary.h} ../{input.R,strict.R} *.R series.sh Makevars "$w/"
cd "$w"
PKG_CFLAGS="-fopenmp -ffp-contract=off ${EXTRA_FLAGS:-}" PKG_LIBS=-fopenmp R CMD SHLIB batch.c polychoric_matrix.c
Rscript regression.R
if [[ ${1:-test} == full ]];then
  mkdir -p native/lib
  R_MAKEVARS_USER="$PWD/Makevars" R CMD INSTALL -l "$PWD/native/lib" "${GLASSO_SRC:?absolute path to glasso 1.11 tarball}"
  Rscript ref.R
  bash series.sh
fi

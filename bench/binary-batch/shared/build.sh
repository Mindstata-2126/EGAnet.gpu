#!/bin/bash
set -eu
for dir in "$@";do
 (cd "$dir"
 extra=""; if [[ "$dir" == simd* ]];then extra="-mavx2";fi; PKG_CFLAGS="$extra -fopenmp -ffp-contract=off -mpopcnt" PKG_LIBS="-fopenmp" R CMD SHLIB --preclean batch.c polychoric_matrix.c >build.log 2>&1
 Rscript test.R && Rscript extra.R)
done

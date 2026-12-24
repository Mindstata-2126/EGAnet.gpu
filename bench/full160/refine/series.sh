#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
: "${R_LIBS:=}"
default=$R_LIBS
for i in 1 2 3;do
 if [[ $i == 2 ]];then
 BUILD=native R_LIBS="$PWD/native/lib:$default" Rscript compare-verified.R reuse-24 reuse-16 reference-16
 BUILD=stock Rscript compare-verified.R reuse-16 previous-16 reference-16
 else
 BUILD=stock Rscript compare-verified.R reference-16 previous-16 reuse-16
 BUILD=native R_LIBS="$PWD/native/lib:$default" Rscript compare-verified.R reference-16 reuse-16 reuse-24
 fi
done

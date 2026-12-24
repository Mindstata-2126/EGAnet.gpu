#!/bin/bash
source workspace.sh
cd "$w"
PKG_CFLAGS="-fopenmp -mpopcnt -ffp-contract=off" PKG_LIBS="-fopenmp" R CMD SHLIB batch.c polychoric_matrix.c
Rscript test.R
Rscript extra.R
Rscript compare.R 100 100 160 2 8 >compare.log
Rscript scale.R >scale.tsv
Rscript boot.R 300 12 1000 resampling
Rscript binary-boot.R 300 12 1000 resampling
Rscript trace.R 300 12 1000 resampling >trace.log

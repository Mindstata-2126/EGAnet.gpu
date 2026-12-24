#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
w=$(mktemp -d)
echo "Output: $w"
cp pairs.{c,cu,R} test.R benchmark.R crossover.R "$w"
cd "$w"
PKG_CFLAGS="-fopenmp ${EXTRA_FLAGS:-}" PKG_LIBS="-fopenmp" R CMD SHLIB pairs.c
Rscript test.R cpu
if [[ ${1:-cpu} == gpu ]];then
 Rscript test.R
 Rscript benchmark.R >timings.txt
 Rscript crossover.R >crossover.tsv
fi

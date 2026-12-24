set -euo pipefail
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
w=$(mktemp -d)
echo "Output $w"
cp ../{api.R,adapter.R,boot.R,compare.R,test.R,extra.R,check-native.R,polychoric_matrix.c,polychoric_matrix.h} "$w/"
cp batch.c binary.h scale.R trace.R binary-boot.R "$w/"
cp ../../../tests/testthat/fixtures/data.rds "$w/"

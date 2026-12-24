#!/bin/bash
source workspace.sh
for d in old fused local simd shared simd-shared;do
 mkdir "$w/$d"
 cp ../{api.R,test.R,extra.R,polychoric_matrix.c,polychoric_matrix.h,batch.c,binary.h} "$w/$d/"
 if [[ "$d" = shared ]];then cp batch.c binary.h "$w/$d/"
 elif [[ "$d" != old ]];then patch -s -d "$w/$d" -p1 <"variants/$d.patch";fi
done
cp build.sh measure.R "$w/"
cd "$w"
bash build.sh old fused local simd shared simd-shared
Rscript measure.R old fused local simd >first.tsv
Rscript measure.R old shared simd-shared >second.tsv

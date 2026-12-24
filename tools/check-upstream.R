suppressPackageStartupMessages(library(EGA.optimization))
X<-readRDS("tests/testthat/fixtures/data.rds")$data$four
for(tp in c("parametric","resampling")){
 b<-bootEGA_gpu(X,iter=20L,type=tp,seed=1,device="cpu",ncores=2L,verbose=FALSE,plot.itemStability=FALSE)
 stopifnot(nrow(b$boot.wc)==20L,ncol(b$boot.wc)==ncol(X))
 cat(tp,as.character(packageVersion("EGAnet")),"PASS\n")
}

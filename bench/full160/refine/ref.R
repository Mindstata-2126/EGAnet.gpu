source("common.R")
set.seed(1)
t=proc.time()[3]
z=calc(X,160L,"upstream",16L)
print(proc.time()[3]-t)
saveRDS(z,"reference.rds",compress=FALSE)

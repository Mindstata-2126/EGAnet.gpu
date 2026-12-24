# Experimental strict path for complete binary resampling on Linux.
# Call in a fresh, single-threaded Rscript process with no GPU context.
source("api.R")
strict_boot <- function(X, B, workers=16L, seed=1L, schedule="static"){
  stopifnot(.Platform$OS.type=="unix", is.matrix(X),all(X %in% 1:2),workers>=2L,B>=workers,
            schedule %in% c("static","balanced"))
  state <- new.env()
  state$hits <- 0L
  stage <- function(iterations,datalist=NULL,FUN,...,export=TRUE,packages="EGAnet",
                    ncores,progress=TRUE,clear=FALSE){
    a <- list(...)
    stopifnot(iterations==B,length(a)==6L,a[[2]]=="resampling",length(datalist)==B)
    make <- getFromNamespace("reproducible_bootstrap","EGAnet")
    samples <- lapply(datalist,function(s)make(seed=s,data=a[[1]],type=a[[2]],case_sequence=a[[3]],mvrnorm_parameters=a[[4]]))
    arr <- simplify2array(samples)
    stopifnot(length(dim(arr))==3L,all(arr %in% 1:2))
    storage.mode(arr)<-"integer"
    # Workers run the upstream network and community stages unchanged.
    # Use one native thread before fork to avoid nested parallelism.
    cors <- batch(arr,1L)
    chunks <- split(seq_len(B),rep(seq_len(workers),length.out=B))
    if(schedule=="balanced"){
      # Deterministic round-robin assignment after sorting by mean absolute correlation.
      cost <- apply(abs(cors),3,mean)
      chunks <- split(order(cost,decreasing=TRUE),rep(seq_len(workers),length.out=B))
    }
    force(FUN)
    work <- function(ids){
      original <- getFromNamespace("polychoric.matrix","EGAnet")
      i <- 0L; hits <- 0L
      cached <- function(data,na.data,empty.method,empty.value,...){
        stopifnot(identical(dim(data),dim(samples[[i]])),all(data==samples[[i]]),empty.method[1]=="none")
        hits <<- hits+1L
        ans <- cors[,,i]
        dimnames(ans)<-list(colnames(data),colnames(data))
        ans
      }
      # Only a forked worker's in-memory namespace is affected.
      assignInNamespace("polychoric.matrix",cached,ns="EGAnet")
      on.exit(assignInNamespace("polychoric.matrix",original,ns="EGAnet"))
      out <- vector("list",length(ids))
      for(j in seq_along(ids)){
        i <- ids[j]
        out[[j]] <- do.call(FUN,c(list(datalist[[i]]),a))
      }
      list(ids=ids,out=out,hits=hits)
    }
    groups <- parallel::mclapply(chunks,work,mc.cores=workers,mc.set.seed=FALSE)
    out <- vector("list",B)
    for(group in groups){
      if(inherits(group,"try-error"))stop(as.character(group))
      out[group$ids] <- group$out
      state$hits <- state$hits+group$hits
    }
    out
  }
  f <- EGAnet::bootEGA
  environment(f) <- list2env(list(parallel_process=stage),parent=environment(f))
  set.seed(seed)
  result <- f(data=X,iter=B,seed=seed,ncores=workers,type="resampling",plot.itemStability=FALSE,verbose=FALSE)
  stopifnot(state$hits==B)
  result
}

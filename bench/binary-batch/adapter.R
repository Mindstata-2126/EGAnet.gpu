source("api.R")
orig <- EGA.optimization:::.auto_correlate_batch
edited <- orig
tracker <- new.env()
tracker$count <- 0
hook <- function(X, ids, em, precise) {
  stopifnot(em==0,!precise)
  tracker$count <- tracker$count + length(ids)
  a <- EGA.optimization:::.rs_sub(X,ids)
  storage.mode(a) <- "integer"
  batch(a,16L)
}
rewrite <- function(expr){
 if(!is.call(expr)) return(expr)
 if(identical(expr[[1]],as.name(".Call")) && identical(expr[[2]],as.name("egk_cpu_polychoric_idx")))
   return(quote(batch_hook(X,idx,em,poly_precise)))
 as.call(lapply(as.list(expr),rewrite))
}
body(edited)<-rewrite(body(orig))
environment(edited)<-list2env(list(batch_hook=hook),parent=environment(orig))
select_engine<-function(e){
 tracker$count<-0
 assignInNamespace(".auto_correlate_batch",if(e=="C16") edited else orig,ns="EGA.optimization")
}


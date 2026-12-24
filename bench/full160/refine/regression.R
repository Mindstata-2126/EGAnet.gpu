source("common.R")
source("reuse.R")
old <- EGAnet:::glasso_legacy
invisible(try(with_path_reuse(stop("restore")),silent=TRUE))
stopifnot(identical(old, EGAnet:::glasso_legacy))
for (j in c(307,902)) {
  set.seed(j)
  x <- X[sample.int(100,90),sample.int(100,16)]
  a <- calc(x,20L,"upstream",2L)
  b <- with_path_reuse(calc(x,20L,"balanced",2L))
  z <- check(a,b)
  print(z)
  stopifnot(z$exact,z$masks,identical(old, EGAnet:::glasso_legacy))
}
# Exercise the exact dispatch used inside glasso_legacy, including invalidation.
with_path_reuse({
  dispatch <- environment(EGAnet:::glasso_legacy)$do.call
  f <- glasso::glassopath
  args <- list(s=diag(4),rholist=c(.2,.1))
  first <- dispatch(f,args)
  stopifnot(identical(first,dispatch(f,args)))
  args$s[1,2] <- args$s[2,1] <- .6
  second <- dispatch(f,args)
  stopifnot(!identical(first,second),identical(second,do.call(f,args)))
})

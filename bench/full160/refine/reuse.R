# Memoize only the most recent deterministic path, in this R process.
# The EBIC penalty changes with gamma. The glasso arguments do not.
with_path_reuse <- function(expr) {
  ns <- asNamespace("EGAnet")
  original <- get("glasso_legacy", ns)
  target <- glasso::glassopath
  previous <- NULL
  saved <- NULL
  dispatch <- function(what, args, ..., envir = parent.frame()) {
    if (!identical(what, target)) return(base::do.call(what, args, ..., envir=envir))
    if (!is.null(saved) && identical(args, previous, num.eq=FALSE, single.NA=FALSE)) return(saved)
    result <- base::do.call(what, args, ..., envir=envir)
    previous <<- args
    saved <<- result
    result
  }
  hooks <- new.env(parent=environment(original))
  hooks$do.call <- dispatch
  modified <- original
  environment(modified) <- hooks
  on.exit(assignInNamespace("glasso_legacy", original, ns="EGAnet"))
  assignInNamespace("glasso_legacy", modified, ns="EGAnet")
  force(expr)
}

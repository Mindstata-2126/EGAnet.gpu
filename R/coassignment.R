#' How often do two items share a community?
#'
#' @param x Integer membership matrix with one row per replicate and one
#'   column per item, for example the boot.wc component of a bootEGA fit.
#' @param device Use the CPU or explicitly request CUDA.
#' @param threads Number of CPU threads (1 to 64).
#' @param denominator Use replicates with both assignments observed (pairwise)
#'   or all replicates (all, as in EGAnet's create_consensus).
#' @return A symmetric matrix of proportions. Pairwise results are NA if
#'   the two items are never observed together.
#' @export
#' @examples
#' coassignment(matrix(c(1L, 2L, 1L, 1L, 1L, 1L), 3L))
coassignment <- function(x, device = c("cpu","cuda"), threads = 1L,
                         denominator = c("pairwise","all")) {
  device <- match.arg(device)
  denominator <- match.arg(denominator)
  stopifnot(is.matrix(x), is.numeric(x), ncol(x)>0L, ncol(x)<=4096L, nrow(x)>0L,
            is.numeric(threads), length(threads)==1, is.finite(threads),
            threads>=1, threads<=64, threads==trunc(threads))
  if (!is.integer(x)) {
    stopifnot(all(is.na(x) | (is.finite(x) & abs(x)<2^31 & x==trunc(x))))
    storage.mode(x) <- "integer"
  }
  b <- nrow(x)
  p <- ncol(x)
  if (device=="cpu") {
    z <- .Call(egk_pairs_cpu,x,as.integer(threads))
  } else {
    .egpu_init()
    z <- .egpu_launch(2L,"egk_pairs",list(x,b,p,2L*p*p),
       c("int","int_scalar","int_scalar","int_scratch"),
       c(FALSE,FALSE,FALSE,TRUE),32L*p*p,128L)[[4L]]
  }
  i <- seq_len(p*p)
  d <- if (denominator=="all") b else z[p*p+i]
  a <- z[i]/d
  a[d==0] <- NA_real_
  matrix(a,p,p,dimnames=if (!is.null(colnames(x))) list(colnames(x),colnames(x)) else NULL)
}

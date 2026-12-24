dll <- dyn.load("batch.so")
sym <- getNativeSymbolInfo("r_polychoric_batch", dll)
batch <- function(x, threads=16L) .Call(sym, x, as.integer(threads))

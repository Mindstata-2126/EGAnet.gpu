pick <- function(obj,k) {
 if(k=="stability")return(unname(unlist(list(obj$stability$dimension.stability,obj$stability$item.stability$item.stability))))
 unname(unlist(obj[[k]]))
}

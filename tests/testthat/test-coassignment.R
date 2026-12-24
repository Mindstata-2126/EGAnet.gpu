test_that("pairwise and upstream denominators are explicit", {
  x <- matrix(c(1L,2L,NA,1L,1L,2L,1L,1L,2L,1L,NA,2L),4L)
  expect_equal(coassignment(x)[1,2],1)
  expect_equal(coassignment(x,denominator="all")[1,2],.75)
  expect_equal(coassignment(x,denominator="all"), matrix(vapply(seq_len(ncol(x)^2), function(i) {a=(i-1)%%ncol(x)+1;b=(i-1)%/%ncol(x)+1;sum(x[,a]==x[,b],na.rm=TRUE)/nrow(x)},0),ncol(x)))
  expect_true(all(is.na(coassignment(matrix(NA_integer_,3,2)))))
  expect_error(coassignment(matrix(1.5,4,3)))
  expect_error(coassignment(matrix(1L,3,3),threads=0))
})

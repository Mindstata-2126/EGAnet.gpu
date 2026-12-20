# Run at the repository root after installing this package.
library(EGAnet.gpu)
source("tools/check-upstream.R",local=TRUE)
testthat::test_dir("tests/testthat",package="EGAnet.gpu",reporter="summary",stop_on_failure=TRUE)

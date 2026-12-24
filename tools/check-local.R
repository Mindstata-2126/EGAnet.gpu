# Run at the repository root after installing this package.
library(EGA.optimization)
source("tools/check-upstream.R",local=TRUE)
testthat::test_dir("tests/testthat",package="EGA.optimization",reporter="summary",stop_on_failure=TRUE)

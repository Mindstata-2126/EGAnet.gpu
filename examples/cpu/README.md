# CPU · check questionnaire stability

From the repository root run `Rscript examples/cpu/stability.R`. This compares the installed package with EGAnet on the same synthetic five-category questionnaire and seed. It shows a frequency table of dimension counts and the number of matching partitions. Use the upstream result for interpretation if the checks disagree.

For the strict binary experiment on Linux, use `bash bench/full160/check.sh strict` with the December 24 upstream snapshot. The experimental path reuses identical binary tables, then retains upstream network estimation and community detection. It stops on unsupported input. See the [full comparison](../../bench/full160/README.md).

If only the correlation matrix is needed, see [the shared C wrapper](../../bench/binary-batch/shared/README.md). Its timing excludes subsequent statistical stages.

# Equivalence tests under a restricted wild cluster bootstrap (EXPLORATORY; review response)

Two one-sided tests of the mean matched-pair difference D, clustered by pool. Analytic: the registered CR1 / t(G-1) test. Bootstrap: restricted wild cluster bootstrap-t, Webb six-point weights (enumerated where 6^G <= 200,000, else 99,999 draws, seed 20261222). p: larger of the two one-sided p-values; equivalence at a margin when p < 0.05.

| subset | pairs | G | mean D | ±1 analytic / bootstrap | ±0.5 analytic / bootstrap | ±0.25 analytic / bootstrap | tightest margin, analytic | tightest margin, bootstrap | weights |
|---|---|---|---|---|---|---|---|---|---|
| All, all pairs | 65 | 18 | -0.10 | <0.0001 / <0.0001 | 0.0005 / 0.0097 | 0.0753 / 0.0868 | ±0.5 | ±0.5 | 99999 random draws |
| Pathology, all pairs | 35 | 6 | +0.02 | <0.0001 / 0.0026 | 0.0007 / 0.0221 | 0.0150 / 0.0534 | ±0.25 | ±0.5 | all 46656 (enumerated) |
| Vision, all pairs | 23 | 8 | -0.02 | 0.0001 / 0.0027 | 0.0056 / 0.0141 | 0.0748 / 0.1015 | ±0.5 | ±0.5 | 99999 random draws |
| Text, all pairs | 7 | 4 | -0.92 | 0.3983 / 0.3765 | 0.8917 / 0.7924 | 0.9554 / 0.8503 | none | none | all 1296 (enumerated) |
| Image, all pairs | 58 | 14 | +0.00 | <0.0001 / <0.0001 | <0.0001 / 0.0005 | 0.0017 / 0.0103 | ±0.25 | ±0.25 | 99999 random draws |
| All, primary pairs | 18 | 18 | -0.34 | 0.0061 / 0.0068 | 0.2507 / 0.2543 | 0.6427 / 0.6355 | ±1 | ±1 | 99999 random draws |
| Image, primary pairs | 14 | 14 | -0.08 | 0.0002 / 0.0007 | 0.0268 / 0.0265 | 0.2063 / 0.2164 | ±0.5 | ±0.5 | 99999 random draws |

# Reproducing the study

## 1. Registered results, from this repository alone (CPU, seconds)

```bash
pip install -r requirements.txt        # or requirements-lock.txt for the exact environment
python code/verify_v3.py --root .
```

The gate recomputes estimands A–E (paper Sections VI-A to VI-C; Tables 7, 8 and 9) from `results/pools/*.json`
and compares every field with `results/battery.json`. It also confirms that the analysis code matches the
registration. Exit code 0 means all 55 checks passed.

The primary-pair random-intercept model is degenerate by design (one observation per pool). The gate checks it
for the documented degeneracy instead of comparing optimiser noise.

## 1b. Revision analyses (review response, December 2026)

Eight scripts produce every number added in the revisions. Install the pinned environment, then run them from the
repository root:

```bash
pip install -r requirements-lock.txt
```

| Script and exact command | Paper | Committed output | Needs |
|---|---|---|---|
| `python code/secondary_and_weighting.py` | VI-E8, Suppl. Table S15 | `results/reviewer/secondary_and_weighting.{json,md}` | repository only |
| `python code/unmatched_pairs.py` | VI-E2, Table 9 | `results/reviewer/unmatched_pairs.{json,md}` | repository only |
| `python code/matched_composition.py` | VI-A (composition paragraph) | `results/reviewer/matched_composition.json` | repository only |
| `python code/tost_wild_cluster_bootstrap.py` | VI-E3, Suppl. Table S18 | `results/reviewer/tost_wild_cluster_bootstrap.{csv,md}` | repository only |
| `python code/make_table_s16.py` | VI-E9, VII-D, Suppl. Tables S16-S17 | `results/reviewer/table_S16_oracle.tex`, `table_S17_oracle_counts.tex`, `oracle_quoted_numbers.json` | repository only (reads the committed audit output) |
| `python code/oracle_bound_audit.py --logits $LOGITS` | VI-E9, Suppl. Tables S16-S17 | `results/reviewer/oracle_bound_audit.{json,md}` | held-out logits |
| `python code/class_conditional_convergence.py --logits $LOGITS --pools aircraft cifar100 food101` | VI-E8, Suppl. Table S15 (converged row) | `results/reviewer/class_conditional_convergence.json` | held-out logits |
| `python code/class_conditional_cap_check.py --logits $LOGITS --pools dtd eurosat pets aircraft` | IV-E, VI-E8 | `results/reviewer/class_conditional_cap_check.json` | held-out logits |

The five repository-only scripts take a few seconds each on a CPU and reproduce their committed outputs exactly in
the pinned environment. The other three need the held-out logits:

```bash
python code/fetch_features.py --record 24718177 --root ~/cka_study --only dtd   # one small dataset + all held-out logits
LOGITS=~/cka_study/TMLR_v3/results/pools                                          # holds <pool>_logits.npz
```

The class-conditional refits dominate their run time: tens of minutes per high-class pool on the two-core machine
we used, seconds to minutes for the others. Every printed rate is rounded half up by
one function (`oracle_bound_audit.fmt`), so every percentage in Table S16 equals the ratio of the integer counts in
Table S17 rounded that way.

**Gated encoders.** The Zenodo record holds the logits of 170 of the 206 dataset-encoder pairs. The other 36 are
the six gated pathology encoders, which must be regenerated (section 3). Without them the pathology pools cannot be
audited from the public archive, and `oracle_bound_audit.py` and `class_conditional_cap_check.py` list them as
skipped. The committed pathology results of both were produced with the same scripts on the project Drive, which
holds every encoder (`results/reviewer/oracle_bound_audit_pathology_drive.json`, and the pathology entries of
`results/reviewer/class_conditional_cap_check.json`).

**Library versions.** `requirements.txt` gives minimum versions; `requirements-lock.txt` pins the environment in
which all of the above was last run (Python 3.13, Linux x86_64). In it the gate passes, the repository-only scripts
reproduce their committed outputs exactly, and the parameter-free fusion rules reproduce every registered fused
accuracy exactly. The class-conditional rule is refitted by L-BFGS, and a near-tie prediction can resolve
differently across library builds: in the pinned environment 18 of the 600 vision and text set-folds differ from
the registered record by one input (at most 0.045 points); on Colab one of the 330 pathology set-folds differs
(BRACS, 0.11 points). The library versions of the registered Colab run were not recorded, so we cannot name an
environment that reproduces every class-conditional fit exactly. `verify_v3.py` prints the versions it runs with.

## 2. Exploratory analyses, from the published features (CPU; about an hour)

```bash
pip install -r requirements-extract.txt   # only if you will refit probes
python code/fetch_features.py --record 24718177 --root ~/cka_study
export V3_DRIVE=~/cka_study
```

`fetch_features.py` downloads and verifies every archive, then builds `~/cka_study/TMLR_v3/` with the features,
held-out logits, registration, manifests, per-pool records and a copy of `code/`. Then run:

- `notebooks/07_reviewer_analyses.ipynb`: competence gaps, calipers, strong candidates, dependence, cross-fitted
  regret, hybrid rules, Algorithm 1, other similarity measures, other outcome metrics (Section VI-E; Table 10, Supplementary Tables S2–S3).
- `notebooks/08_reviewer_round2.ipynb`: pilot-dataset exclusion, gated rule tests, fully nested selection, probe
  C, multiplicity, encoder validation (Sections VI-E and IV-C; Supplementary Tables S4–S5).

**Gated encoders.** The Zenodo record leaves out the features and logits of the six gated pathology encoders
(UNI, UNI2-h, Virchow2, H-optimus-0, Prov-GigaPath, Hibou-B). Notebooks 07 and 08 need every encoder's logits in a
pool, so after downloading they run on the vision and text pools as they are; for the pathology pools, first obtain
these models from their authors and regenerate their features (notebook 01) and logits (notebook 04).

The notebooks were written for Colab with Google Drive. Outside Colab, skip the `drive.mount` cell; the code reads
`V3_DRIVE`. Both notebooks first assert that the saved logits reproduce every registered utility and regret.
Fully nested selection (notebook 08, S3) refits probes and is the slow part; a GPU helps.

To re-run the registered analysis itself on the downloaded features, run `notebooks/04_analysis.ipynb`. It checks
the code against the registration before running.

## 3. Everything from raw public data (GPU)

1. **Notebook 00:** set up the project folder and run the tests. It would also write a *new* registration; keep
   `registration/prereg.json` from this repository if you want to check against ours.
2. **Notebooks 01–03:** extract features. The datasets download automatically, except BRACS, SICAPv2 and MHIST,
   which must be obtained from their creators; the expected paths are in `code/config.py`. Gated encoders need a
   Hugging Face token with each licence accepted. CTransPath needs its released checkpoint.
3. **Notebook 04:** the registered analysis. **Notebook 05:** the paper tables.

Every feature file is checked against the dataset manifest's row hash, so the rows align with ours. Exact
floating-point equality with our features is not guaranteed across GPU and library versions. Regenerated
features should reproduce our numbers to the precision reported in the paper; we have checked this only for the
pilot encoders (Section IV-D).

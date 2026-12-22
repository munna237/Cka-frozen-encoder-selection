# Paper → files

Section and table numbers refer to the IEEE Access version; "S" tables are in its supplementary material.

| Paper | What | Files |
|---|---|---|
| III-A, III-G | pools, anchors, matching, estimands, registration | `code/pairs.py`, `code/run_pipeline.py`, `code/analysis.py`, `registration/prereg.json` |
| III-B | linear CKA | `code/cka.py` |
| III-C | per-fold logit protocol, probe | `code/folds.py`, `tests/test_core.py` |
| III-D | fusion rules (Eqs. 4–5) | `code/fusion.py` |
| III-H | verification protocol | `code/verify_v3.py`, `code/prereg.py`, `registration/timeline.json` |
| IV-A, Table 1 | pools and datasets | `manifests/`, `code/imgcache.py`, `code/text_arm.py` |
| IV-B, Table 2 | encoders, extraction | `code/encoders.py`, `code/extract.py`, `code/ctranspath_worker.py`, `code/hf_worker.py`, `features_provenance/`, `logs/` |
| IV-C | encoder validation | `code/reviewer2.py` (S8), `results/reviewer/reviewer2_analyses.md` |
| IV-C, Table 3 | CTransPath correction | `pilot/` (pilot features), `code/ctranspath_worker.py` |
| IV-D | pilot feature continuity, ResNet-50 provenance | `results/v2_consistency.csv`, `results/resnet50_provenance_mhist.csv` |
| IV-E | probe solver; secondary-rule iteration cap | `tests/test_core.py`, `results/fusion_fit_log.csv` |
| V, Tables 4–6; Supplementary Tables S6–S11 | pilot and general-vision extension | `pilot/` (own README and `verify_claims.py`) |
| VI-A, Table 6 | estimands A and C | `results/battery.json`, `results/paper_tables.md` |
| VI-A, Supplementary Table S1 | every pool, primary pairs | `results/pools/*.json`, `results/reviewer/reviewer2_analyses.md` (S7) |
| VI-A | composition of the matched pairs relative to the base | `code/matched_composition.py` → `results/reviewer/matched_composition.json` |
| VI-B, Table 7 | estimand D (selection regret) | `results/battery.json` |
| VI-C, Table 8 | estimands B and E | `results/battery.json` |
| VI-D | text pools | `results/paper_tables.md` (leave-one-pool-out) |
| VI-E, Supplementary Table S2 | caliper sensitivity | `results/reviewer/reviewer_analyses.md` (R2) |
| VI-E, Table 10 | other similarity measures | `results/reviewer/reviewer_analyses.md` (R7) |
| VI-E, Supplementary Table S3 | cross-fitted regret, hybrid rules | `results/reviewer/reviewer_analyses.md` (R5) |
| VI-E2, Table 9, Supplementary Tables S12–S13 | matched vs. unmatched pairs across the 20 pools | `code/unmatched_pairs.py` → `results/reviewer/unmatched_pairs.{json,md}` (reproduces R9 of `reviewer_analyses.json`, adds per-pool rows and intervals) |
| VI-E, Supplementary Table S15 | secondary fusion rules; equal pool weighting; leave-one-pool-out TOST | `code/secondary_and_weighting.py` → `results/reviewer/secondary_and_weighting.{json,md}` |
| VI-E3, Supplementary Table S18 | equivalence tests under a restricted wild cluster bootstrap (few-cluster robustness; review response) | `code/tost_wild_cluster_bootstrap.py` → `results/reviewer/tost_wild_cluster_bootstrap.{csv,md}` |
| VI-E9, Supplementary Table S16 | teacher-level oracle vs score-level fusion (review response; run complete: 20 pools x 3 rules, 930 set-folds per rule) | `code/oracle_bound_audit.py` → `results/reviewer/oracle_bound_audit.{json,md}` (pathology pools run on the project Drive: `oracle_bound_audit_pathology_drive.json`); `code/make_table_s16.py` → `results/reviewer/table_S16_oracle.tex` (the table as printed) and `oracle_quoted_numbers.json` (the maxima quoted in VI-E9 and the response letter) |
| VI-E8, Supplementary Table S15 (converged row) | class-conditional rule refitted to convergence (review response) | `code/class_conditional_convergence.py` → `results/reviewer/class_conditional_convergence.json`; which pools' matched-pair fits stop at the limit (IV-E, VI-E8): fit log in `results/paper_tables.md` plus `code/class_conditional_cap_check.py` → `results/reviewer/class_conditional_cap_check.json` for the pools analysed before the log (pathology pools run on the project Drive, which holds the gated encoders) |
| VI-E, Supplementary Table S4 | without the pilot's datasets | `results/reviewer/reviewer2_analyses.md` (S1) |
| VI-E, Supplementary Table S5 | fully nested selection | `results/reviewer/reviewer2_analyses.md` (S3) |
| VI-E | gated rule, probe C, multiplicity, consistency | `results/reviewer/reviewer2_analyses.md` (S2, S4, S5, S6) |
| VII, Fig. 2, Table 11 | controlled study | `pilot/code/synthetic_study.py`, `pilot/results/`; Fig. 2 itself: `code/make_figure2_heatmap.py` → `figures/figure3_synthetic_heatmap.{png,pdf}`; interactive 3D version of Fig. 2(a): `code/make_figure2_3d.py` → `figures/figure2a_interactive_3d.html` |
| Fig. 1 | overview | `code/make_figure1.py` → `figures/figure1_overview.{pdf,png}`, from `results/battery.json` and `results/reviewer/` (S7, R5); panel (b) intervals: percentile bootstrap over pools, seed 0 |

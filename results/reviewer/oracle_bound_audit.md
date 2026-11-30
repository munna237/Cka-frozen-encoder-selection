# Teacher-level oracle versus score-level fusion (EXPLORATORY; review response)

**Status: complete.** All 20 pools, all three fusion rules, 930 set-folds per rule. Earlier commits marked "partial" or "in progress" were snapshots taken while the run was going; this file and `oracle_bound_audit.json` are the final result, from which every number in Section VI-E9 and Supplementary Table S16 is generated.

Rescued: inputs on which every teacher in the fusion set is top-1 incorrect but the fused prediction is correct, over every fusion set of the registered analysis (base, and base plus each candidate) and every fold. Above oracle: set-folds whose fused accuracy exceeds the teacher-level oracle.

| pool | domain | rule | rescued (% of all inputs) | rescued (% of the inputs every teacher in the set misclassifies) | above oracle | max fused - oracle (pp) |
|---|---|---|---|---|---|---|
| ag_news | text | mean_logits | 0.09 | 1.8 | 0/40 | -3.55 |
| ag_news | text | mean_probs | 0.01 | 0.1 | 0/40 | -2.93 |
| ag_news | text | class_conditional | 0.03 | 0.7 | 0/40 | -2.45 |
| aircraft | vision | mean_logits | 1.46 | 8.5 | 0/45 | -7.65 |
| aircraft | vision | mean_probs | 0.15 | 0.9 | 0/45 | -6.00 |
| aircraft | vision | class_conditional | 1.42 | 8.3 | 0/45 | -4.50 |
| banking77 | text | mean_logits | 0.23 | 5.1 | 0/40 | -1.90 |
| banking77 | text | mean_probs | 0.01 | 0.2 | 0/40 | -1.10 |
| banking77 | text | class_conditional | 0.07 | 1.6 | 0/40 | -1.35 |
| cifar100 | vision | mean_logits | 0.20 | 5.1 | 0/45 | -2.17 |
| cifar100 | vision | mean_probs | 0.02 | 0.4 | 0/45 | -2.10 |
| cifar100 | vision | class_conditional | 0.15 | 3.8 | 0/45 | -1.98 |
| country211 | vision | mean_logits | 2.17 | 3.7 | 0/45 | -6.10 |
| country211 | vision | mean_probs | 0.16 | 0.3 | 0/45 | -5.25 |
| country211 | vision | class_conditional | 2.21 | 3.7 | 0/45 | -2.60 |
| dtd | vision | mean_logits | 0.60 | 6.2 | 0/45 | -2.39 |
| dtd | vision | mean_probs | 0.09 | 1.0 | 0/45 | -1.60 |
| dtd | vision | class_conditional | 0.71 | 7.2 | 0/45 | -2.13 |
| emotion | text | mean_logits | 2.23 | 18.0 | 0/40 | -20.16 |
| emotion | text | mean_probs | 0.09 | 0.8 | 0/40 | -7.84 |
| emotion | text | class_conditional | 0.49 | 4.0 | 0/40 | -7.38 |
| eurosat | vision | mean_logits | 0.04 | 5.6 | 0/45 | -0.90 |
| eurosat | vision | mean_probs | 0.00 | 0.2 | 0/45 | -0.58 |
| eurosat | vision | class_conditional | 0.02 | 3.0 | 0/45 | -0.47 |
| food101 | vision | mean_logits | 0.30 | 5.7 | 0/45 | -2.32 |
| food101 | vision | mean_probs | 0.02 | 0.4 | 0/45 | -1.67 |
| food101 | vision | class_conditional | 0.19 | 3.7 | 0/45 | -1.90 |
| gtsrb | vision | mean_logits | 0.02 | 21.4 | 0/45 | -0.28 |
| gtsrb | vision | mean_probs | 0.00 | 0.5 | 0/45 | -0.08 |
| gtsrb | vision | class_conditional | 0.02 | 16.3 | 0/45 | -0.03 |
| newsgroups20 | text | mean_logits | 0.72 | 4.7 | 0/40 | -5.04 |
| newsgroups20 | text | mean_probs | 0.03 | 0.2 | 0/40 | -6.49 |
| newsgroups20 | text | class_conditional | 0.67 | 4.4 | 0/40 | -4.77 |
| pets | vision | mean_logits | 0.03 | 2.7 | 0/45 | -0.54 |
| pets | vision | mean_probs | 0.00 | 0.0 | 0/45 | -0.68 |
| pets | vision | class_conditional | 0.08 | 6.8 | 0/45 | -0.54 |
| sst5 | text | mean_logits | 2.54 | 8.5 | 0/40 | -19.54 |
| sst5 | text | mean_probs | 0.24 | 0.8 | 0/40 | -13.58 |
| sst5 | text | class_conditional | 1.06 | 3.6 | 0/40 | -12.00 |
| trec_coarse | text | mean_logits | 0.50 | 13.0 | 0/40 | -7.89 |
| trec_coarse | text | mean_probs | 0.00 | 0.1 | 0/40 | -2.66 |
| trec_coarse | text | class_conditional | 0.16 | 4.2 | 0/40 | -2.84 |
| bracs | pathology | mean_logits | 1.59 | 10.5 | 0/55 | -8.58 |
| bracs | pathology | mean_probs | 0.02 | 0.1 | 0/55 | -7.60 |
| bracs | pathology | class_conditional | 0.51 | 3.3 | 0/55 | -5.96 |
| crc_val_7k | pathology | mean_logits | 0.00 | 20.0 | 0/55 | +0.00 |
| crc_val_7k | pathology | mean_probs | 0.00 | 0.0 | 0/55 | +0.00 |
| crc_val_7k | pathology | class_conditional | 0.00 | 0.0 | 0/55 | +0.00 |
| mhist | pathology | mean_logits | 1.68 | 35.7 | 0/55 | -15.56 |
| mhist | pathology | mean_probs | 0.00 | 0.0 | 0/55 | -3.80 |
| mhist | pathology | class_conditional | 0.00 | 0.0 | 0/55 | -3.65 |
| nct_crc_100k | pathology | mean_logits | 0.01 | 3.6 | 0/55 | +0.00 |
| nct_crc_100k | pathology | mean_probs | 0.00 | 0.0 | 0/55 | -0.02 |
| nct_crc_100k | pathology | class_conditional | 0.00 | 1.3 | 3/55 | +0.02 |
| pcam | pathology | mean_logits | 0.47 | 8.9 | 0/55 | -0.86 |
| pcam | pathology | mean_probs | 0.00 | 0.0 | 0/55 | -1.77 |
| pcam | pathology | class_conditional | 0.76 | 14.4 | 0/55 | -0.16 |
| sicapv2 | pathology | mean_logits | 1.57 | 23.5 | 0/55 | -6.81 |
| sicapv2 | pathology | mean_probs | 0.00 | 0.0 | 0/55 | -4.73 |
| sicapv2 | pathology | class_conditional | 0.35 | 5.2 | 0/55 | -3.10 |

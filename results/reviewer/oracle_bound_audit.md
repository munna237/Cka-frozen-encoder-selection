# Teacher-level oracle versus score-level fusion (EXPLORATORY; review response)

**Status: complete.** All 20 pools, all three fusion rules, 930 set-folds per rule. Earlier commits marked "partial" or "in progress" were snapshots taken while the run was going; this file and `oracle_bound_audit.json` are the final result, from which every number in Section VI-E9 and Supplementary Table S16 is generated.

Rescued: inputs on which every teacher in the fusion set is top-1 incorrect but the fused prediction is correct, over every fusion set of the registered analysis (base, and base plus each candidate) and every fold. Above oracle: set-folds whose fused accuracy exceeds the teacher-level oracle. Every number is rounded half up (oracle_bound_audit.fmt).

| pool | domain | rule | rescued (% of all inputs) | rescued (% of the inputs every teacher in the set misclassifies) | above oracle | max fused - oracle (pp) |
|---|---|---|---|---|---|---|
| ag_news | text | mean_logits | 0.09 | 1.8 | 0/40 | -3.550 |
| ag_news | text | mean_probs | 0.01 | 0.1 | 0/40 | -2.925 |
| ag_news | text | class_conditional | 0.04 | 0.7 | 0/40 | -2.450 |
| aircraft | vision | mean_logits | 1.46 | 8.5 | 0/45 | -7.646 |
| aircraft | vision | mean_probs | 0.15 | 0.9 | 0/45 | -5.997 |
| aircraft | vision | class_conditional | 1.42 | 8.3 | 0/45 | -4.498 |
| banking77 | text | mean_logits | 0.23 | 5.1 | 0/40 | -1.902 |
| banking77 | text | mean_probs | 0.01 | 0.2 | 0/40 | -1.101 |
| banking77 | text | class_conditional | 0.07 | 1.6 | 0/40 | -1.351 |
| cifar100 | vision | mean_logits | 0.20 | 5.1 | 0/45 | -2.175 |
| cifar100 | vision | mean_probs | 0.02 | 0.4 | 0/45 | -2.100 |
| cifar100 | vision | class_conditional | 0.15 | 3.8 | 0/45 | -1.975 |
| country211 | vision | mean_logits | 2.17 | 3.7 | 0/45 | -6.100 |
| country211 | vision | mean_probs | 0.16 | 0.3 | 0/45 | -5.250 |
| country211 | vision | class_conditional | 2.21 | 3.7 | 0/45 | -2.600 |
| dtd | vision | mean_logits | 0.60 | 6.2 | 0/45 | -2.394 |
| dtd | vision | mean_probs | 0.09 | 1.0 | 0/45 | -1.596 |
| dtd | vision | class_conditional | 0.71 | 7.2 | 0/45 | -2.128 |
| emotion | text | mean_logits | 2.23 | 18.0 | 0/40 | -20.156 |
| emotion | text | mean_probs | 0.09 | 0.8 | 0/40 | -7.844 |
| emotion | text | class_conditional | 0.49 | 4.0 | 0/40 | -7.375 |
| eurosat | vision | mean_logits | 0.04 | 5.6 | 0/45 | -0.900 |
| eurosat | vision | mean_probs | 0.00 | 0.2 | 0/45 | -0.575 |
| eurosat | vision | class_conditional | 0.02 | 3.0 | 0/45 | -0.475 |
| food101 | vision | mean_logits | 0.30 | 5.7 | 0/45 | -2.325 |
| food101 | vision | mean_probs | 0.02 | 0.4 | 0/45 | -1.675 |
| food101 | vision | class_conditional | 0.19 | 3.7 | 0/45 | -1.900 |
| gtsrb | vision | mean_logits | 0.02 | 21.4 | 0/45 | -0.275 |
| gtsrb | vision | mean_probs | 0.00 | 0.5 | 0/45 | -0.075 |
| gtsrb | vision | class_conditional | 0.02 | 16.3 | 0/45 | -0.025 |
| newsgroups20 | text | mean_logits | 0.72 | 4.7 | 0/40 | -5.041 |
| newsgroups20 | text | mean_probs | 0.03 | 0.2 | 0/40 | -6.494 |
| newsgroups20 | text | class_conditional | 0.67 | 4.4 | 0/40 | -4.768 |
| pets | vision | mean_logits | 0.03 | 2.7 | 0/45 | -0.543 |
| pets | vision | mean_probs | 0.00 | 0.0 | 0/45 | -0.679 |
| pets | vision | class_conditional | 0.08 | 6.8 | 0/45 | -0.543 |
| sst5 | text | mean_logits | 2.54 | 8.5 | 0/40 | -19.544 |
| sst5 | text | mean_probs | 0.24 | 0.8 | 0/40 | -13.575 |
| sst5 | text | class_conditional | 1.06 | 3.6 | 0/40 | -11.995 |
| trec_coarse | text | mean_logits | 0.50 | 13.0 | 0/40 | -7.890 |
| trec_coarse | text | mean_probs | 0.00 | 0.1 | 0/40 | -2.658 |
| trec_coarse | text | class_conditional | 0.16 | 4.2 | 0/40 | -2.841 |
| bracs | pathology | mean_logits | 1.59 | 10.5 | 0/55 | -8.578 |
| bracs | pathology | mean_probs | 0.02 | 0.1 | 0/55 | -7.605 |
| bracs | pathology | class_conditional | 0.51 | 3.3 | 0/55 | -5.962 |
| crc_val_7k | pathology | mean_logits | 0.00 | 20.0 | 0/55 | +0.000 |
| crc_val_7k | pathology | mean_probs | 0.00 | 0.0 | 0/55 | +0.000 |
| crc_val_7k | pathology | class_conditional | 0.00 | 0.0 | 0/55 | +0.000 |
| mhist | pathology | mean_logits | 1.68 | 35.7 | 0/55 | -15.556 |
| mhist | pathology | mean_probs | 0.00 | 0.0 | 0/55 | -3.803 |
| mhist | pathology | class_conditional | 0.00 | 0.0 | 0/55 | -3.651 |
| nct_crc_100k | pathology | mean_logits | 0.01 | 3.6 | 0/55 | +0.000 |
| nct_crc_100k | pathology | mean_probs | 0.00 | 0.0 | 0/55 | -0.025 |
| nct_crc_100k | pathology | class_conditional | 0.00 | 1.3 | 3/55 | +0.025 |
| pcam | pathology | mean_logits | 0.47 | 8.9 | 0/55 | -0.860 |
| pcam | pathology | mean_probs | 0.00 | 0.0 | 0/55 | -1.767 |
| pcam | pathology | class_conditional | 0.76 | 14.4 | 0/55 | -0.158 |
| sicapv2 | pathology | mean_logits | 1.57 | 23.5 | 0/55 | -6.808 |
| sicapv2 | pathology | mean_probs | 0.00 | 0.0 | 0/55 | -4.729 |
| sicapv2 | pathology | class_conditional | 0.35 | 5.2 | 0/55 | -3.098 |

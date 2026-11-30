# Teacher-level oracle versus score-level fusion (EXPLORATORY; review response)

Rescued: inputs on which every teacher in the fusion set is top-1 incorrect but the fused prediction is correct, over every fusion set of the registered analysis (base, and base plus each candidate) and every fold. Above oracle: set-folds whose fused accuracy exceeds the teacher-level oracle.

| pool | domain | rule | rescued (% of inputs) | rescued (% of all-wrong) | above oracle | max fused - oracle (pp) |
|---|---|---|---|---|---|---|
| ag_news | text | mean_logits | 0.09 | 1.8 | 0/40 | -3.55 |
| ag_news | text | mean_probs | 0.01 | 0.1 | 0/40 | -2.93 |
| aircraft | vision | mean_logits | 1.46 | 8.5 | 0/45 | -7.65 |
| aircraft | vision | mean_probs | 0.15 | 0.9 | 0/45 | -6.00 |
| banking77 | text | mean_logits | 0.23 | 5.1 | 0/40 | -1.90 |
| banking77 | text | mean_probs | 0.01 | 0.2 | 0/40 | -1.10 |
| cifar100 | vision | mean_logits | 0.20 | 5.1 | 0/45 | -2.17 |
| cifar100 | vision | mean_probs | 0.02 | 0.4 | 0/45 | -2.10 |
| country211 | vision | mean_logits | 2.17 | 3.7 | 0/45 | -6.10 |
| country211 | vision | mean_probs | 0.16 | 0.3 | 0/45 | -5.25 |
| dtd | vision | mean_logits | 0.60 | 6.2 | 0/45 | -2.39 |
| dtd | vision | mean_probs | 0.09 | 1.0 | 0/45 | -1.60 |
| emotion | text | mean_logits | 2.23 | 18.0 | 0/40 | -20.16 |
| emotion | text | mean_probs | 0.09 | 0.8 | 0/40 | -7.84 |
| eurosat | vision | mean_logits | 0.04 | 5.6 | 0/45 | -0.90 |
| eurosat | vision | mean_probs | 0.00 | 0.2 | 0/45 | -0.58 |
| food101 | vision | mean_logits | 0.30 | 5.7 | 0/45 | -2.32 |
| food101 | vision | mean_probs | 0.02 | 0.4 | 0/45 | -1.67 |
| gtsrb | vision | mean_logits | 0.02 | 21.4 | 0/45 | -0.28 |
| gtsrb | vision | mean_probs | 0.00 | 0.5 | 0/45 | -0.08 |
| newsgroups20 | text | mean_logits | 0.72 | 4.7 | 0/40 | -5.04 |
| newsgroups20 | text | mean_probs | 0.03 | 0.2 | 0/40 | -6.49 |
| pets | vision | mean_logits | 0.03 | 2.7 | 0/45 | -0.54 |
| pets | vision | mean_probs | 0.00 | 0.0 | 0/45 | -0.68 |
| sst5 | text | mean_logits | 2.54 | 8.5 | 0/40 | -19.54 |
| sst5 | text | mean_probs | 0.24 | 0.8 | 0/40 | -13.58 |
| trec_coarse | text | mean_logits | 0.50 | 13.0 | 0/40 | -7.89 |
| trec_coarse | text | mean_probs | 0.00 | 0.1 | 0/40 | -2.66 |

Not audited: bracs (missing encoders: h_optimus_0, hibou_b, prov_gigapath, uni, uni2_h, virchow2); crc_val_7k (missing encoders: h_optimus_0, hibou_b, prov_gigapath, uni, uni2_h, virchow2); mhist (missing encoders: h_optimus_0, hibou_b, prov_gigapath, uni, uni2_h, virchow2); nct_crc_100k (missing encoders: h_optimus_0, hibou_b, prov_gigapath, uni, uni2_h, virchow2); pcam (missing encoders: h_optimus_0, hibou_b, prov_gigapath, uni, uni2_h, virchow2); sicapv2 (missing encoders: h_optimus_0, hibou_b, prov_gigapath, uni, uni2_h, virchow2)

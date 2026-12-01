"""Supplementary Table S16 (teacher-level oracle vs score-level fusion) from the audit output.

Reads results/reviewer/oracle_bound_audit.json (written by code/oracle_bound_audit.py),
refuses to run unless the audit is marked complete with all 20 pools and all three
rules, and writes the LaTeX table exactly as it appears in the supplement, together
with the maxima quoted in Section VI-E9 of the paper and in the response letter, and the
oracle exceedances and correlations of the controlled study (Section VII) on both of its grids.

    python code/make_table_s16.py  ->  results/reviewer/table_S16_oracle.tex
                                       results/reviewer/oracle_quoted_numbers.json
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oracle_bound_audit import fmt  # noqa: E402  one rounding rule (half up) for every printed number

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RD = os.path.join(REPO, "results", "reviewer")
RULES = ("mean_logits", "mean_probs", "class_conditional")
ORDER = [("bracs", "BRACS"), ("sicapv2", "SICAPv2"), ("mhist", "MHIST"), ("crc_val_7k", "CRC-VAL-HE-7K"),
         ("nct_crc_100k", "NCT-CRC-HE-100K"), ("pcam", "PCam"), ("dtd", "DTD"), ("aircraft", "FGVC-Aircraft"),
         ("eurosat", "EuroSAT"), ("pets", "Oxford Pets"), ("food101", "Food-101"), ("cifar100", "CIFAR-100"),
         ("gtsrb", "GTSRB"), ("country211", "Country211"), ("emotion", "Emotion"), ("ag_news", "AG News"),
         ("banking77", "Banking77"), ("trec_coarse", "TREC"), ("newsgroups20", "20 Newsgroups"), ("sst5", "SST-5")]

HEAD = r"""\begin{table}[!htb]
\caption{Exploratory: inputs rescued by fusion and set-folds above the teacher-level oracle, by pool and fusion rule. Rescued inputs are inputs on which every teacher in the fusion set is top-1 incorrect but the fused prediction is correct, pooled over every fusion set of the registered analysis and every fold. Two denominators are shown: \% all, rescued inputs as a percentage of all inputs; \% all-wrong, rescued inputs as a percentage of the inputs every teacher in the set misclassifies. $>$Oracle: set-folds whose fused accuracy exceeds the teacher-level oracle.}
\label{tab:oracle}
\centering
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{l ccc ccc ccc}
\toprule
& \multicolumn{3}{c}{\textbf{Logit averaging}} & \multicolumn{3}{c}{\textbf{Probability averaging}} & \multicolumn{3}{c}{\textbf{Class-conditional}} \\
\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10}
\textbf{Pool} & """ + " & ".join([r"\shortstack{\textbf{Rescued,}\\\textbf{\% all}} & \shortstack{\textbf{Rescued,}\\\textbf{\% all-wrong}} & \textbf{$>$Oracle}"] * 3) + r""" \\
\midrule"""
HEAD17 = r"""\begin{table}[!htb]
\caption{Exploratory: the counts behind Table~S16, by pool. Input--set total: inputs $\times$ fusion sets, the denominator of the ``\% all'' columns of Table~S16 (each fusion set covers every input once across the folds). All-wrong: input--set pairs on which every teacher in the set is top-1 incorrect, the denominator of the ``\% all-wrong'' columns; it depends on the teacher set only, not on the fusion rule. Rescued: those on which the fused prediction is correct, the numerator of both. Set-folds: the denominator of the $>$Oracle columns.}
\label{tab:oracle-counts}
\centering
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{l rrrr rrr r}
\toprule
& & & & & \multicolumn{3}{c}{\textbf{Rescued}} & \\
\cmidrule(lr){6-8}
\textbf{Pool} & \textbf{Inputs} & \textbf{Sets} & \shortstack{\textbf{Input--set}\\\textbf{total}} & \textbf{All-wrong} & \shortstack{\textbf{Logit}\\\textbf{avg.}} & \shortstack{\textbf{Prob.}\\\textbf{avg.}} & \shortstack{\textbf{Class-}\\\textbf{cond.}} & \textbf{Set-folds} \\
\midrule"""
TAIL = "\\bottomrule\n\\end{tabular}\n\\end{table}"


def main():
    a = json.load(open(os.path.join(RD, "oracle_bound_audit.json")))
    st = a.get("status", {})
    assert st.get("complete") and len(a["pools"]) == 20 and not a["unauditable"], "audit is not complete"
    assert all(r in a["pools"][p] for p, _ in ORDER for r in RULES), "a pool is missing a rule"
    rows = []
    for key, label in ORDER:
        cells = []
        for r in RULES:
            s = a["pools"][key][r]
            cells += [fmt(s['rescued_pct_of_inputs'], 2), fmt(s['rescued_pct_of_all_wrong'] or 0, 1),
                      f"{s['set_folds_fused_above_oracle']}/{s['set_folds_total']}"]
        rows.append(label + " & " + " & ".join(cells) + r" \\")
    open(os.path.join(RD, "table_S16_oracle.tex"), "w").write(HEAD + "\n" + "\n".join(rows) + "\n" + TAIL + "\n")

    # Table S17: the counts behind S16. Every fusion set covers each input once across the
    # folds, so the input-set total is n_inputs x fusion_sets; the counts are recovered from
    # the stored rates and must be integers (asserted), so they are exact, not rounded.
    crow = []
    for key, label in ORDER:
        rec = json.load(open(os.path.join(REPO, "results", "pools", f"{key}.json")))
        v = a["pools"][key]
        n, sets = int(rec["n_inputs"]), int(v["mean_logits"]["fusion_sets"])
        tot = n * sets

        def count(pct):
            x = pct * tot / 100
            assert abs(x - round(x)) < 1e-6, (key, pct, x)
            return int(round(x))
        aw = count(v["mean_logits"]["all_wrong_pct_of_inputs"])
        for r in RULES:     # the all-wrong count depends only on the teacher set, not on the rule
            assert count(v[r]["all_wrong_pct_of_inputs"]) == aw and v[r]["fusion_sets"] == sets
        resc = [count(v[r]["rescued_pct_of_inputs"]) for r in RULES]
        crow.append(f"{label} & {n:,} & {sets} & {tot:,} & {aw:,} & " + " & ".join(f"{x:,}" for x in resc)
                    + f" & {v['mean_logits']['set_folds_total']}" + r" \\")
    open(os.path.join(RD, "table_S17_oracle_counts.tex"), "w").write(HEAD17 + "\n" + "\n".join(crow) + "\n" + TAIL + "\n")

    q = {}
    for r in RULES:
        v = {p: a["pools"][p][r] for p in a["pools"]}
        mi = max(v, key=lambda p: v[p]["rescued_pct_of_inputs"])
        mw = max(v, key=lambda p: v[p]["rescued_pct_of_all_wrong"] or 0)
        q[r] = {"max_rescued_pct_of_all_inputs": [round(v[mi]["rescued_pct_of_inputs"], 3), mi],
                "max_rescued_pct_of_all_wrong_inputs": [round(v[mw]["rescued_pct_of_all_wrong"], 2), mw],
                "set_folds_fused_above_oracle": f"{sum(x['set_folds_fused_above_oracle'] for x in v.values())}/"
                                                f"{sum(x['set_folds_total'] for x in v.values())}",
                "max_fused_minus_oracle_pp": round(max(x["max_fused_minus_oracle_pp"] for x in v.values()), 3)}
    # controlled study (Section VII): both grids, learned class-conditional rule
    import pandas as pd
    from scipy.stats import spearmanr
    pr = os.path.join(REPO, "pilot", "results")
    c = pd.read_csv(os.path.join(pr, "criteria_results.csv"))      # 405-configuration competence grid (VII-B, VII-D)
    d = pd.read_csv(os.path.join(pr, "dissoc_results.csv"))        # 125-configuration grid (VII-C)
    ec = c["gain"] - c["headroom"]
    ed = d["fused_acc"] - (1 - d["double_fault"])
    sim = {"grid_405": {"configs": len(c), "fused_above_oracle": int((ec > 1e-12).sum()),
                        "max_fused_minus_oracle_pp": round(100 * float(ec.max()), 3),
                        "rho_headroom_gain": round(float(spearmanr(c["headroom"], c["gain"])[0]), 3),
                        "rho_headroom_gain_without_exceedances": round(float(spearmanr(c["headroom"][ec <= 1e-12], c["gain"][ec <= 1e-12])[0]), 3),
                        "rho_cka_gain": round(float(spearmanr(c["cka"], c["gain"])[0]), 3)},
           "grid_125": {"configs": len(d), "fused_above_oracle": int((ed > 1e-12).sum()),
                        "max_fused_minus_oracle_pp": round(100 * float(ed.max()), 3),
                        "rho_cka_gain": round(float(spearmanr(d["cka"], d["gain"])[0]), 3)}}
    json.dump({"source": "results/reviewer/oracle_bound_audit.json (status: complete)", "by_rule": q,
               "controlled_study": sim},
              open(os.path.join(RD, "oracle_quoted_numbers.json"), "w"), indent=1)
    print(json.dumps({"by_rule": q, "controlled_study": sim}, indent=1))


if __name__ == "__main__":
    main()

"""Few-cluster robustness of the registered equivalence tests (EXPLORATORY; review response).

The registered two one-sided tests (estimand C) use cluster-robust (CR1) standard errors
with a t(G-1) reference, G being the number of pools. With few clusters such standard
errors can be anti-conservative. This script repeats each one-sided test with a
restricted wild cluster bootstrap-t (WCR; Cameron, Gelbach and Miller 2008), clustered
by pool, imposing each null in turn (mean = -margin, mean = +margin), and reports the
larger of the two one-sided p-values as the bootstrap TOST p-value.

Weights: Webb's six-point distribution, recommended when clusters are few. Where
6**G <= 200,000 (pathology, G = 6; text, G = 4) every weight vector is enumerated, so
those p-values are exact for the bootstrap distribution; otherwise 99,999 draws with a
fixed seed. The test statistic is the same intercept-only CR1 t statistic as
inference.cluster_robust_ols, and the analytic p-values are recomputed with the
registered function inference.tost_equivalence, which this script first checks
against results/battery.json.

Reads only results/pools/*.json, so it runs on a CPU from the repository alone:

    python code/tost_wild_cluster_bootstrap.py
    -> results/reviewer/tost_wild_cluster_bootstrap.{csv,md}
"""

from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
os.environ.setdefault("V3_DRIVE", REPO)

from inference import cluster_robust_ols, tost_equivalence  # noqa: E402

MARGINS = (1.0, 0.5, 0.25)
WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
B = 99_999
SEED = 20261222
ENUMERATE_UP_TO = 200_000


def load_pairs(repo=REPO):
    rows = []
    for f in sorted(os.listdir(os.path.join(repo, "results", "pools"))):
        if not f.endswith(".json"):
            continue
        r = json.load(open(os.path.join(repo, "results", "pools", f)))
        for p in r["pairs"]:
            if p["category"] == "matched" and np.isfinite(p["diff"]):
                rows.append((r["pool"], r["domain"], float(p["diff"]), bool(p.get("primary"))))
    d = pd.DataFrame(rows, columns=["pool", "domain", "D", "primary"])
    d["image"] = d.domain.isin(["pathology", "vision"])
    return d


def cr1_t(Y, cl_idx, G, mu0):
    """Intercept-only CR1 t statistic against mu0 for each row of Y (draws x n)."""
    n = Y.shape[1]
    m = Y.mean(1)
    S = np.zeros((Y.shape[0], G))
    np.add.at(S.T, cl_idx, (Y - m[:, None]).T)
    V = (S ** 2).sum(1) / n ** 2 * G / (G - 1)
    return (m - mu0) / np.sqrt(V)


def weight_draws(G, rng):
    if 6 ** G <= ENUMERATE_UP_TO:
        return np.array(list(itertools.product(WEBB, repeat=G))), f"all {6 ** G} (enumerated)"
    return rng.choice(WEBB, size=(B, G)), f"{B} random draws"


def wcr_onesided(y, cl, mu0, side, rng):
    """side 'lo': H0 mean <= mu0 (reject for large t); 'hi': H0 mean >= mu0 (reject for small t)."""
    _, idx = np.unique(cl, return_inverse=True)
    G = int(idx.max()) + 1
    t_obs = cr1_t(y[None, :], idx, G, mu0)[0]
    W, how = weight_draws(G, rng)
    t_star = cr1_t(mu0 + W[:, idx] * (y - mu0)[None, :], idx, G, mu0)
    p = (t_star >= t_obs).mean() if side == "lo" else (t_star <= t_obs).mean()
    return float(p), how


def main():
    pairs = load_pairs()
    assert len(pairs) == 65 and pairs.pool.nunique() == 18 and int(pairs.primary.sum()) == 18

    # the analytic test must reproduce the registered figures
    bat = json.load(open(os.path.join(REPO, "results", "battery.json")))["all"]
    a = cluster_robust_ols(pairs.D.values, pairs.pool.values)
    assert abs(a["estimate"][0] - bat["A_matched_null_all_pairs"]["cluster_robust"]["estimate_pp"]) < 1e-9
    _, i0 = np.unique(pairs.pool.values, return_inverse=True)
    assert abs(cr1_t(pairs.D.values[None, :], i0, i0.max() + 1, 0.0)[0] - a["t"][0]) < 1e-10

    rng = np.random.default_rng(SEED)
    subsets = {
        "All, all pairs": pairs,
        "Pathology, all pairs": pairs[pairs.domain == "pathology"],
        "Vision, all pairs": pairs[pairs.domain == "vision"],
        "Text, all pairs": pairs[pairs.domain == "text"],
        "Image, all pairs": pairs[pairs.image],
        "All, primary pairs": pairs[pairs.primary],
        "Image, primary pairs": pairs[pairs.primary & pairs.image],
    }
    out = []
    for label, d in subsets.items():
        y, cl = d.D.values, d.pool.values
        row = {"subset": label, "pairs": len(d), "G": int(d.pool.nunique()), "mean_D": float(y.mean())}
        for mg in MARGINS:
            row[f"p_analytic_{mg}"] = tost_equivalence(y, cl, mg)["p_tost"]
            p_lo, how = wcr_onesided(y, cl, -mg, "lo", rng)
            p_hi, _ = wcr_onesided(y, cl, +mg, "hi", rng)
            row[f"p_bootstrap_{mg}"] = max(p_lo, p_hi)
        row["tightest_analytic"] = next((m for m in sorted(MARGINS) if row[f"p_analytic_{m}"] < 0.05), None)
        row["tightest_bootstrap"] = next((m for m in sorted(MARGINS) if row[f"p_bootstrap_{m}"] < 0.05), None)
        row["weights"] = how
        out.append(row)
    res = pd.DataFrame(out)
    rd = os.path.join(REPO, "results", "reviewer")
    os.makedirs(rd, exist_ok=True)
    res.to_csv(os.path.join(rd, "tost_wild_cluster_bootstrap.csv"), index=False)

    def f(p):
        return "<0.0001" if p < 1e-4 else f"{p:.4f}"

    def m(x):
        return "none" if x is None or (isinstance(x, float) and np.isnan(x)) else f"±{x:g}"

    L = ["# Equivalence tests under a restricted wild cluster bootstrap (EXPLORATORY; review response)", "",
         "Two one-sided tests of the mean matched-pair difference D, clustered by pool. Analytic: the registered "
         "CR1 / t(G-1) test. Bootstrap: restricted wild cluster bootstrap-t, Webb six-point weights "
         f"(enumerated where 6^G <= {ENUMERATE_UP_TO:,}, else {B:,} draws, seed {SEED}). "
         "p: larger of the two one-sided p-values; equivalence at a margin when p < 0.05.", "",
         "| subset | pairs | G | mean D | ±1 analytic / bootstrap | ±0.5 analytic / bootstrap | "
         "±0.25 analytic / bootstrap | tightest margin, analytic | tightest margin, bootstrap | weights |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in out:
        L.append(f"| {r['subset']} | {r['pairs']} | {r['G']} | {r['mean_D']:+.2f} | "
                 + " | ".join(f"{f(r[f'p_analytic_{mg}'])} / {f(r[f'p_bootstrap_{mg}'])}" for mg in MARGINS)
                 + f" | {m(r['tightest_analytic'])} | {m(r['tightest_bootstrap'])} | {r['weights']} |")
    open(os.path.join(rd, "tost_wild_cluster_bootstrap.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    return res


if __name__ == "__main__":
    main()

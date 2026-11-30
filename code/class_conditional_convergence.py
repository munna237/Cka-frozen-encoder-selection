"""Is the class-conditional (secondary) result an artifact of non-converged fits?
(EXPLORATORY; review response.)

The secondary class-conditional rule is fitted by L-BFGS with the registered limit
of 500 iterations, which many fits on the high-class pools reached. This script
refits that rule, for every fusion set the matched-pair analysis uses (the base,
and the base plus each member of a matched pair), once at the registered budget
and once with a much larger budget, records whether each fit converged, and
recomputes the matched-pair estimands (A) and (C) with the refitted utilities
substituted for the audited pools (all other pools keep their registered values).

Inputs: results/pools/*.json and the held-out logits (pools/<pool>_logits.npz).

    python code/class_conditional_convergence.py --logits <dir> \
        --pools aircraft banking77 cifar100 food101 [--max-iter 20000]
    -> results/reviewer/class_conditional_convergence.{json,md}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
os.environ.setdefault("V3_DRIVE", REPO)

import fusion  # noqa: E402
from inference import cluster_robust_ols, tost_equivalence  # noqa: E402


def fold_acc(Z, members, m, y, seed, max_iter):
    model = fusion.IdentifiedClassConditionalFusion(seed=seed, max_iter=max_iter).fit([Z[b][~m] for b in members], y[~m])
    pred = model.predict_logits([Z[b][m] for b in members]).argmax(1)
    return float((pred == y[m]).mean() * 100), bool(model.res_.success), int(model.res_.nit)


def refit_pool(rec, z, max_iter):
    Z = {k[2:]: z[k] for k in z.files if k.startswith("Z_")}
    y, masks = z["y"], z["masks"].astype(bool)
    base, seed = list(rec["base"]), int(rec["seed"])
    pairs = [p for p in rec["pairs"] if p["category"] == "matched"]
    cands = sorted({p["high"] for p in pairs} | {p["low"] for p in pairs})
    out = {"budgets": {}}
    for budget in (500, max_iter):
        acc, conv, iters = {}, [], []
        for name, members in [("__base__", base)] + [(c, base + [c]) for c in cands]:
            row = [fold_acc(Z, members, m, y, seed, budget) for m in masks]
            acc[name] = np.array([r[0] for r in row])
            conv += [r[1] for r in row]; iters += [r[2] for r in row]
        util = {c: acc[c] - acc["__base__"] for c in cands}
        diffs = {(p["high"], p["low"]): float(np.mean(util[p["high"]] - util[p["low"]])) for p in pairs}
        out["budgets"][str(budget)] = {"fits": len(conv), "converged": int(sum(conv)), "max_iterations_used": int(max(iters)),
                                       "pair_diffs": {f"{h}|{l}": v for (h, l), v in diffs.items()}}
    # registered values for the same pairs, and agreement of the 500-iteration refit with them
    reg = {f"{p['high']}|{p['low']}": float(p["diff_class_conditional"]) for p in pairs}
    out["registered_pair_diffs"] = reg
    out["refit500_max_abs_dev_from_registered"] = float(max(abs(out["budgets"]["500"]["pair_diffs"][k] - v) for k, v in reg.items()))
    out["candidates_refitted"] = cands
    return out


def estimands(recs, override):
    P = []
    for r in recs:
        for p in r["pairs"]:
            if p["category"] != "matched":
                continue
            d = p["diff_class_conditional"]
            if r["pool"] in override:
                d = override[r["pool"]][f"{p['high']}|{p['low']}"]
            P.append((r["pool"], d, bool(p.get("primary"))))
    d = np.array([x[1] for x in P]); cl = np.array([x[0] for x in P])
    prim = [x for x in P if x[2]]
    a = cluster_robust_ols(d, cl); pr = cluster_robust_ols(np.array([x[1] for x in prim]), np.array([x[0] for x in prim]))
    tost = [m for m in (1.0, 0.5, 0.25) if tost_equivalence(d, cl, margin=m)["equivalent"]]
    f = lambda r: {"estimate": float(r["estimate"][0]), "ci": [float(r["ci_low"][0]), float(r["ci_high"][0])], "p": float(r["p"][0])}  # noqa: E731
    return {"all_pairs": f(a), "primary": f(pr), "tost_tightest": min(tost) if tost else None}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits", required=True)
    ap.add_argument("--pools", nargs="+", required=True)
    ap.add_argument("--max-iter", type=int, default=20000)
    a = ap.parse_args(argv)
    rd = os.path.join(REPO, "results")
    recs = [json.load(open(os.path.join(rd, "pools", f))) for f in sorted(os.listdir(os.path.join(rd, "pools"))) if f.endswith(".json")]
    outp = os.path.join(rd, "reviewer", "class_conditional_convergence.json")
    res = json.load(open(outp)) if os.path.exists(outp) else {"note": "EXPLORATORY (review response)", "max_iter": a.max_iter, "pools": {}}
    for p in a.pools:
        rec = next(r for r in recs if r["pool"] == p)
        t0 = time.time()
        res["pools"][p] = refit_pool(rec, np.load(os.path.join(a.logits, f"{p}_logits.npz"), allow_pickle=False), a.max_iter)
        b = res["pools"][p]["budgets"]
        print(f"{p}: 500 it converged {b['500']['converged']}/{b['500']['fits']}; {a.max_iter} it converged "
              f"{b[str(a.max_iter)]['converged']}/{b[str(a.max_iter)]['fits']} (max used {b[str(a.max_iter)]['max_iterations_used']}); "
              f"500-it refit vs registered max |dev| {res['pools'][p]['refit500_max_abs_dev_from_registered']:.3f} pp  ({time.time()-t0:.0f}s)", flush=True)
        json.dump(res, open(outp, "w"), indent=1)
    big = str(a.max_iter)
    res["estimands_registered"] = estimands(recs, {})
    res["estimands_with_converged_refits"] = estimands(recs, {p: v["budgets"][big]["pair_diffs"] for p, v in res["pools"].items()})
    json.dump(res, open(outp, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("estimands_registered", "estimands_with_converged_refits")}, indent=1))


if __name__ == "__main__":
    main()

"""Audit of the teacher-level oracle as a bound on fusion (EXPLORATORY; review response).

The oracle accuracy of a teacher set S is the fraction of inputs that at least one
teacher in S classifies correctly (top-1). It bounds SELECTION among the teachers'
predictions, but not score-level fusion: averaging logits or probabilities can put
the true class on top when every teacher's own top-1 is wrong. This script counts
how often that happens on the registered held-out predictions.

For every pool, every fusion set used by the registered analysis (the base B and
B with each candidate added), every fusion rule, and every fold, it records:
  * all_wrong   inputs on which every teacher in the set is top-1 incorrect
  * rescued     of those, inputs the fused prediction gets right
  * fused_acc, oracle_acc  (fused accuracy may exceed the teacher-level oracle)

Before anything is reported, every recomputed per-fold fused accuracy of the two
parameter-free rules is asserted equal to the registered record (results/pools/
<pool>.json: base_fold_acc and utility_per_fold). The class-conditional rule is
refitted by L-BFGS, which can differ in the last prediction across scipy/BLAS builds;
its largest deviation from the record is reported with its results.

Inputs: the per-pool records in results/pools/ and the held-out logits
(pools/<pool>_logits.npz, from heldout_logits.zip on Zenodo or the project Drive).
Encoders whose logits are absent (the six gated pathology encoders are not on
Zenodo) make a pool unauditable; such pools are listed and skipped, never
partially reported.

    python code/oracle_bound_audit.py --logits <dir with <pool>_logits.npz> \
        [--rules mean_logits mean_probs class_conditional] [--pools ...]
    -> results/reviewer/oracle_bound_audit.{json,md}  (merged with any existing run)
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

RULES = ("mean_logits", "mean_probs", "class_conditional")


def fmt(x, nd, sign=False):
    """Round half up at nd decimals, the one rule used for every printed number. Rates here are
    exact multiples of 1/n, so x is first written to 9 decimals, which removes binary floating-point
    noise (0.035 stored as 0.034999...) before rounding."""
    from decimal import Decimal, ROUND_HALF_UP
    d = Decimal(f"{x:.9f}").quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    return f"{d:+}" if sign else f"{d}"


def fold_fused(Z, members, m, y, rule, seed):
    Zva = [Z[b][m] for b in members]
    if rule == "class_conditional":
        model = fusion.IdentifiedClassConditionalFusion(seed=seed).fit([Z[b][~m] for b in members], y[~m])
        out = model.predict_logits(Zva)
    else:
        out = fusion.fuse(Zva, rule)
    return np.asarray(out).argmax(1)


def audit_pool(rec, z, rules):
    Z = {k[2:]: z[k] for k in z.files if k.startswith("Z_")}
    y, masks = z["y"], z["masks"].astype(bool)
    base = list(rec["base"]); seed = int(rec["seed"])
    cands = [c for c in rec["utility_per_fold"]["mean_logits"]]
    missing = sorted(set(base + cands) - set(Z))
    if missing:
        return None, missing
    top1 = {e: Z[e].argmax(1) for e in base + cands}
    out = {}
    for rule in rules:
        sets = {"__base__": base, **{c: base + [c] for c in cands}}
        per = {}
        for name, members in sets.items():
            rows = []
            for f, m in enumerate(masks):
                yf = y[m]
                correct_any = np.zeros(m.sum(), bool)
                for e in members:
                    correct_any |= top1[e][m] == yf
                pred = fold_fused(Z, members, m, y, rule, seed)
                fused_ok = pred == yf
                n = int(m.sum())
                rows.append({"n": n, "all_wrong": int((~correct_any).sum()),
                             "rescued": int((~correct_any & fused_ok).sum()),
                             "fused_acc": float(fused_ok.mean() * 100), "oracle_acc": float(correct_any.mean() * 100)})
            per[name] = rows
        # agreement with the registered records. The parameter-free rules must match
        # exactly. The class-conditional rule is refitted by L-BFGS (often stopping at the
        # registered iteration limit), so a different scipy/BLAS build can flip a near-tie
        # prediction; its deviation from the record is measured and reported, not asserted.
        reg_base = np.asarray(rec["base_fold_acc"][rule])
        got_base = np.array([r["fused_acc"] for r in per["__base__"]])
        devs = [np.abs(got_base - reg_base)]
        for c in cands:
            got_fused = np.array([r["fused_acc"] for r in per[c]])
            reg_fused = reg_base + np.asarray(rec["utility_per_fold"][rule][c])
            devs.append(np.abs(got_fused - reg_fused))
        devs = np.concatenate(devs)
        if rule != "class_conditional":
            assert devs.max() < 1e-9, (rec["pool"], rule, "does not reproduce the registered record", devs.max())
        reproduction = {"max_abs_dev_pp": float(devs.max()), "set_folds_differing": int((devs > 1e-9).sum()),
                        "set_folds": int(devs.size)}
        # summaries
        allsets = [r for rows in per.values() for r in rows]
        n_tot = sum(r["n"] for r in allsets)
        aw_tot = sum(r["all_wrong"] for r in allsets)
        rs_tot = sum(r["rescued"] for r in allsets)
        exceed = [r["fused_acc"] - r["oracle_acc"] for r in allsets]
        out[rule] = {
            "fusion_sets": len(per), "folds": len(masks),
            "rescued_pct_of_inputs": rs_tot / n_tot * 100,
            "rescued_pct_of_all_wrong": (rs_tot / aw_tot * 100) if aw_tot else None,
            "all_wrong_pct_of_inputs": aw_tot / n_tot * 100,
            "set_folds_fused_above_oracle": int(sum(e > 1e-12 for e in exceed)),
            "set_folds_total": len(exceed),
            "max_fused_minus_oracle_pp": float(max(exceed)),
            "reproduction_of_registered_record": reproduction,
        }
    return out, []


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits", required=True)
    ap.add_argument("--rules", nargs="*", default=list(RULES))
    ap.add_argument("--pools", nargs="*", default=None)
    a = ap.parse_args(argv)
    rd = os.path.join(REPO, "results")
    os.makedirs(os.path.join(rd, "reviewer"), exist_ok=True)
    outp = os.path.join(rd, "reviewer", "oracle_bound_audit.json")
    res = json.load(open(outp)) if os.path.exists(outp) else {
        "note": "EXPLORATORY (review response): teacher-level oracle vs score-level fusion", "pools": {}, "unauditable": {}}
    for f in sorted(os.listdir(os.path.join(rd, "pools"))):
        if not f.endswith(".json"):
            continue
        rec = json.load(open(os.path.join(rd, "pools", f)))
        p = rec["pool"]
        if a.pools and p not in a.pools:
            continue
        lp = os.path.join(a.logits, f"{p}_logits.npz")
        if not os.path.exists(lp):
            res["unauditable"][p] = "no logits file"; continue
        t0 = time.time()
        r, missing = audit_pool(rec, np.load(lp, allow_pickle=False), a.rules)
        if r is None:
            res["unauditable"][p] = "missing encoders: " + ", ".join(missing)
            print(f"{p}: skipped (missing {missing})", flush=True); continue
        res["unauditable"].pop(p, None)
        res["pools"].setdefault(p, {"domain": rec["domain"]}).update(r)
        print(f"{p}: " + "; ".join(f"{k} rescued {v['rescued_pct_of_inputs']:.2f}% of inputs, "
                                   f"fused>oracle in {v['set_folds_fused_above_oracle']}/{v['set_folds_total']}"
                                   for k, v in r.items()) + f"  ({time.time() - t0:.0f}s)", flush=True)
        json.dump(res, open(outp, "w"), indent=1)
    write_md(res)


def write_md(res):
    L = ["# Teacher-level oracle versus score-level fusion (EXPLORATORY; review response)", ""]
    st = res.get("status")
    if st and st.get("complete"):
        L += [f"**Status: complete.** All {st['pools']} pools, all three fusion rules, {st['set_folds_per_rule']} set-folds per rule. "
              "Earlier commits marked \"partial\" or \"in progress\" were snapshots taken while the run was going; this file and "
              "`oracle_bound_audit.json` are the final result, from which every number in Section VI-E9 and Supplementary "
              "Table S16 is generated.", ""]
    L += [
         "Rescued: inputs on which every teacher in the fusion set is top-1 incorrect but the fused prediction is "
         "correct, over every fusion set of the registered analysis (base, and base plus each candidate) and every "
         "fold. Above oracle: set-folds whose fused accuracy exceeds the teacher-level oracle. Every number is "
         "rounded half up (oracle_bound_audit.fmt).", "",
         "| pool | domain | rule | rescued (% of all inputs) | rescued (% of the inputs every teacher in the set misclassifies) | above oracle | max fused - oracle (pp) |",
         "|---|---|---|---|---|---|---|"]
    for p, v in res["pools"].items():
        for rule in RULES:
            if rule not in v:
                continue
            s = v[rule]
            L.append(f"| {p} | {v['domain']} | {rule} | {fmt(s['rescued_pct_of_inputs'], 2)} | "
                     f"{fmt(s['rescued_pct_of_all_wrong'] or 0, 1)} | {s['set_folds_fused_above_oracle']}/{s['set_folds_total']} | "
                     f"{fmt(s['max_fused_minus_oracle_pp'], 3, sign=True)} |")
    if res["unauditable"]:
        L += ["", "Not audited: " + "; ".join(f"{p} ({w})" for p, w in res["unauditable"].items())]
    open(os.path.join(REPO, "results", "reviewer", "oracle_bound_audit.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()

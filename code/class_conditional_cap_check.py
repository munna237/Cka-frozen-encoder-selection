"""Which pools' matched-pair class-conditional fits stop at the registered iteration limit?
(EXPLORATORY; review response.)

The fit log that records L-BFGS convergence was added after the pathology pools and
DTD, FGVC-Aircraft, EuroSAT and Pets had been analysed. For those pools this script
refits the secondary class-conditional rule at the registered budget (500 iterations)
on every fusion set behind the matched pairs (the base, and the base plus each member
of a matched pair) and records how many fits stopped at the limit. Pools whose
encoders are not all in the logits file (the gated pathology encoders are not on
Zenodo) are listed as skipped, never partially reported.

    python code/class_conditional_cap_check.py --logits <dir> --pools dtd eurosat pets ...
    -> results/reviewer/class_conditional_cap_check.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
os.environ.setdefault("V3_DRIVE", REPO)

from class_conditional_convergence import fold_acc  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits", required=True)
    ap.add_argument("--pools", nargs="+", required=True)
    a = ap.parse_args(argv)
    outp = os.path.join(REPO, "results", "reviewer", "class_conditional_cap_check.json")
    res = json.load(open(outp)) if os.path.exists(outp) else {
        "note": "EXPLORATORY (review response): matched-pair class-conditional fits at the registered 500-iteration budget",
        "pools": {}}
    for p in a.pools:
        rec = json.load(open(os.path.join(REPO, "results", "pools", f"{p}.json")))
        z = np.load(os.path.join(a.logits, f"{p}_logits.npz"), allow_pickle=False)
        Z = {k[2:]: z[k] for k in z.files if k.startswith("Z_")}
        pairs = [q for q in rec["pairs"] if q["category"] == "matched"]
        cands = sorted({q["high"] for q in pairs} | {q["low"] for q in pairs})
        missing = sorted((set(rec["base"]) | set(cands)) - set(Z))
        if missing:
            res["pools"][p] = {"skipped": "encoders not in logits file: " + ", ".join(missing)}
        else:
            y, masks, base = z["y"], z["masks"].astype(bool), list(rec["base"])
            rows = [fold_acc(Z, mem, m, y, int(rec["seed"]), 500)
                    for mem in [base] + [base + [c] for c in cands] for m in masks]
            res["pools"][p] = {"classes": int(len(np.unique(y))), "matched_pairs": len(pairs), "fits": len(rows),
                               "stopped_at_limit": int(sum(not r[1] for r in rows)),
                               "max_iterations_used": int(max(r[2] for r in rows))}
        print(p, res["pools"][p], flush=True)
        json.dump(res, open(outp, "w"), indent=1)


if __name__ == "__main__":
    main()

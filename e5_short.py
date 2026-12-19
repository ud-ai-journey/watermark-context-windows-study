"""EXPLORATORY (not pre-specified): detection on very short prefixes (10/20/30 tokens) of the E5 texts, where the
50-200 token results were saturated. No new generation; scoring only."""
import json, os
import numpy as np
import run_experiments as R
from synthid import position_scores, score_prefix
import e5_policies as E
here = os.path.dirname(os.path.abspath(__file__))
gens = {}
for d in ("full", "e3_h", "e3_ctrl", os.path.basename(E.out)):
    gens.update(R.load_gens(os.path.join(here, d)))
T, L, M, P, S = E.T, E.L, E.M, E.P, E.S
lens = [10, 20, 30]
get = lambda pol, H, s, p: (gens[R.job_id("plain", T, 0, 0, s, p, L)] if pol == "plain" else
                           gens[R.job_id("wm", T, H, M, s, p, L) if (T == 0.7 or H == 4) else E.jid("none", H, s, p)] if pol == "none" else gens[E.jid(pol, H, s, p)])
rows = []
for pol in ["none", "mask", "counts", "ngram"]:
    for H in E.HS:
        mode = E.MODE[pol]
        zw = {l: np.full((P, S), np.nan) for l in lens}; zp = {l: np.full((P, S), np.nan) for l in lens}
        for s in range(S):
            for p in range(P):
                for arr, kind in ((zw, pol), (zp, "plain")):
                    t = get(kind, 4 if kind == "plain" else H, s, p)
                    vals, valid = position_scores(t, R.key_for(s), H, M, mode)
                    for l in lens:
                        arr[l][p, s] = score_prefix(vals, valid, l, H, M)[1]
        r = {"policy": pol, "H": H}
        for l in lens:
            w = zw[l][~np.isnan(zw[l])]; q = zp[l][~np.isnan(zp[l])]
            k = int((w > R.Z_THR).sum()); kf = int((q > R.Z_THR).sum())
            r[l] = {"tpr": k / w.size, "tpr_ci": R.wilson(k, w.size), "fpr": kf / q.size, "mean_z": float(w.mean()),
                    "auroc": R.auroc(w, q), "n_wm": int(w.size), "n_plain": int(q.size)}
        rows.append(r)
json.dump(rows, open(os.path.join(E.out, "exploratory_short.json"), "w"), indent=1)
md = [f"# E5 exploratory (T={T}): short prefixes (not pre-specified; n=150 wm / 150 unwm per cell; TPR Wilson CI)\n",
      "| policy | H | " + " | ".join(f"TPR@{l} [CI] | mean z@{l} | AUROC@{l}" for l in lens) + " | FPR@10/20/30 |", "|" + "---|" * (3 + 3 * len(lens))]
for r in rows:
    cells = " | ".join(f"{r[l]['tpr']:.2f} [{r[l]['tpr_ci'][0]:.2f}, {r[l]['tpr_ci'][1]:.2f}] | {r[l]['mean_z']:.2f} | {r[l]['auroc']:.3f}" for l in lens)
    md.append(f"| {r['policy']} | {r['H']} | {cells} | {r[10]['fpr']:.3f}/{r[20]['fpr']:.3f}/{r[30]['fpr']:.3f} |")
open(os.path.join(E.out, "exploratory_short.md"), "w").write("\n".join(md) + "\n"); print("\n".join(md))

"""E7 analysis (numpy only; run with ../.venv/bin/python or e7_qwen/.venv). Reads gens/gens_0of1.jsonl, writes results.json / results.md.
Same metrics as E5 in the main study: distinct-4, loop rate (distinct-4 < 0.5), TPR at z>2.326 for 20/50/100/200 tokens (plain-mean detector only),
FPR on the unwatermarked texts scored with each cell's own detector config and key, geo-mean perplexity under the generating model (biased).
n = 30 texts per cell (10 prompts x 3 seeds); prompt-cluster bootstrap 95% CIs (1000 resamples of the 10 prompts); Wilson for rates."""
import json, sys, os
from e7_lib import *
OUT = os.path.join(HERE, "gens"); P, S = 10, 3; LENS = [20, 50, 100, 200]
G = R.load_gens(OUT)
rec = {}
for f in os.listdir(OUT):
    for ln in open(os.path.join(OUT, f)):
        r = json.loads(ln); rec[r["id"]] = r
jid = lambda cell, H, s, p: f"e7|{cell}|H{H}|T{T}|k{TOPK}|m{M}|s{s}|p{p}|L{L}"
d4 = lambda t: len(set(zip(t, t[1:], t[2:], t[3:]))) / (len(t) - 3)
CELLS = [("plain", 0)] + [(c, H) for c in ("none", "mask") for H in (1, 2, 4, 8)] + [("ctrl", H) for H in (1, 2, 4)]
rows = []
for c, H in CELLS:
    if not all(jid(c, H, s, p) in G for s in range(S) for p in range(P)):
        print("incomplete cell", c, H); continue
    D = np.full((P, S), np.nan); NL = D.copy(); Z = {l: D.copy() for l in LENS}; ZP = {l: D.copy() for l in LENS}; NS = D.copy(); SEC = D.copy()
    mode = "ctx" if c == "mask" else "pair"
    for s in range(S):
        for p in range(P):
            t = G[jid(c, H, s, p)]; D[p, s] = d4(t); NL[p, s] = rec[jid(c, H, s, p)]["nll"]; SEC[p, s] = rec[jid(c, H, s, p)]["sec"] / len(t)
            if c in ("none", "mask"):
                v, ok = position_scores(t, R.key_for(s), H, M, mode)
                tp = G[jid("plain", 0, s, p)]; vp, okp = position_scores(tp, R.key_for(s), H, M, mode)
                for l in LENS:
                    Z[l][p, s] = score_prefix(v, ok, l, H, M)[1]; ZP[l][p, s] = score_prefix(vp, okp, l, H, M)[1]
                NS[p, s] = score_prefix(v, ok, L, H, M)[2]
    f = lambda a: [float(np.nanmean(a)), R.boot_ci(lambda i: np.nanmean(a[i]), P)]
    loops = int((D < 0.5).sum())
    row = {"cell": c, "H": H, "n": int(D.size), "distinct4": f(D), "loop_rate": loops / D.size, "loop_ci": R.wilson(loops, D.size),
           "geo_ppl": [float(np.exp(np.nanmean(NL))), [float(np.exp(x)) for x in R.boot_ci(lambda i: np.nanmean(NL[i]), P)]], "ms_per_token": float(1e3 * np.mean(SEC))}
    if c in ("none", "mask"):
        row["scored_pos_200"] = f(NS); row["tpr"] = {}; row["fpr"] = {}
        for l in LENS:
            k = int((Z[l] > R.Z_THR).sum()); kf = int((ZP[l] > R.Z_THR).sum())
            row["tpr"][l] = [k / Z[l].size, R.wilson(k, Z[l].size)]; row["fpr"][l] = [kf / ZP[l].size, R.wilson(kf, ZP[l].size)]
        row["mean_z_200"] = f(Z[200])
    rows.append(row)
json.dump({"model": MODEL_ID, "T": T, "topk": TOPK, "m": M, "L": L, "prompts": P, "seeds": S, "rows": rows}, open(os.path.join(HERE, "results.json"), "w"), indent=1)
c3 = lambda v, d=3: f"{v[0]:.{d}f} [{v[1][0]:.{d}f}, {v[1][1]:.{d}f}]"
md = [f"# E7: {MODEL_ID} (T={T}, top-k={TOPK}, {L} tokens, m={M}); n = {P*S} texts per cell (10 prompts x 3 seeds, SMALL n); 95% CIs: prompt-cluster bootstrap (10 clusters) for means, Wilson for rates\n",
      "Plain-mean detector only. Perplexity: under the generating model itself (biased), T=1 full vocabulary. FPR: unwatermarked texts scored with each cell's own detector. 'ctrl' = fresh random key at every step (not detectable).\n",
      "| cell | H | distinct-4 | loop rate | geo PPL | scored pos @200 | TPR@20 | TPR@50 | TPR@100 | TPR@200 | FPR@20 | FPR@200 | ms/token |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    if "tpr" in r:
        tp = " | ".join(f"{r['tpr'][l][0]:.2f}" for l in LENS); fp = f"{r['fpr'][20][0]:.2f} | {r['fpr'][200][0]:.2f}"; sc = c3(r["scored_pos_200"], 0)
    else:
        tp = " | ".join("-" for _ in LENS); fp = "- | -"; sc = "-"
    md.append(f"| {r['cell']} | {r['H'] or '-'} | {c3(r['distinct4'])} | {r['loop_rate']:.3f} [{r['loop_ci'][0]:.3f}, {r['loop_ci'][1]:.3f}] | {c3(r['geo_ppl'], 2)} | {sc} | {tp} | {fp} | {r['ms_per_token']:.0f} |")
open(os.path.join(HERE, "results.md"), "w").write("\n".join(md) + "\n"); print("\n".join(md))

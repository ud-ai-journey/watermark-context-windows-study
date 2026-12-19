"""Entropy vs detection (turns 'low entropy explains weak detection' from a guess into a measurement). numpy only.
(1) mean per-token entropy (nats) of the sampling distribution (T=0.7, top-100 renormalised), unwatermarked texts, 10 prompts x 3 seeds each: Qwen3-8B vs GPT-2.
(2) for the Qwen none/mask cells: per-text mean entropy (from the text's own prefix) vs z at 200 tokens; Spearman rho and TPR by entropy tercile.
Descriptive, small n (30 per cell); not pre-specified."""
import json, os
from e7_lib import *
Q = json.load(open(os.path.join(HERE, "entropy_qwen.json"))); GP = json.load(open(os.path.join(HERE, "entropy_gpt2.json")))
jid = lambda c, H, s, p: f"e7|{c}|H{H}|T{T}|k{TOPK}|m{M}|s{s}|p{p}|L{L}"
G = R.load_gens(os.path.join(HERE, "gens"))
rank = lambda a: np.argsort(np.argsort(a)).astype(float)
spear = lambda a, b: float(np.corrcoef(rank(a), rank(b))[0, 1])
out = {}
eq = np.array([[Q[jid("plain", 0, s, p)]["mean_entropy_nats"] for p in range(10)] for s in range(3)]).T      # (10 prompts, 3 seeds)
eg = np.array([[GP[f"s{s}|p{p}"]["top100"] for p in range(10)] for s in range(3)]).T
egf = np.array([[GP[f"s{s}|p{p}"]["full"] for p in range(10)] for s in range(3)]).T
f = lambda a: [float(a.mean()), R.boot_ci(lambda i: a[i].mean(), 10)]
out["entropy_nats_top100"] = {"qwen3_8b_plain": f(eq), "gpt2_plain": f(eg), "gpt2_plain_fullvocab": f(egf), "n_each": int(eq.size)}
out["detection_vs_entropy"] = {}
for c in ("none", "mask"):
    for H in (1, 2, 4, 8):
        mode = "ctx" if c == "mask" else "pair"; z = []; e = []
        for s in range(3):
            for p in range(10):
                t = G[jid(c, H, s, p)]; v, ok = position_scores(t, R.key_for(s), H, M, mode); z.append(score_prefix(v, ok, L, H, M)[1]); e.append(Q[jid(c, H, s, p)]["mean_entropy_nats"])
        z = np.array(z); e = np.array(e); o = np.argsort(e); terc = np.array_split(o, 3)
        out["detection_vs_entropy"][f"{c}_H{H}"] = {"spearman_entropy_vs_z200": spear(e, z), "n": int(z.size),
             "tpr200_by_entropy_tercile_low_mid_high": [float((z[i] > R.Z_THR).mean()) for i in terc], "mean_entropy_by_tercile": [float(e[i].mean()) for i in terc], "mean_z_by_tercile": [float(z[i].mean()) for i in terc]}
# pooled over the 8 watermarked cells
allz = []; alle = []
for c in ("none", "mask"):
    for H in (1, 2, 4, 8):
        mode = "ctx" if c == "mask" else "pair"
        for s in range(3):
            for p in range(10):
                t = G[jid(c, H, s, p)]; v, ok = position_scores(t, R.key_for(s), H, M, mode); allz.append(score_prefix(v, ok, L, H, M)[1]); alle.append(Q[jid(c, H, s, p)]["mean_entropy_nats"])
allz = np.array(allz); alle = np.array(alle); terc = np.array_split(np.argsort(alle), 3)
out["pooled_8_cells"] = {"n": int(allz.size), "spearman": spear(alle, allz), "tpr200_by_tercile": [float((allz[i] > R.Z_THR).mean()) for i in terc], "mean_entropy_by_tercile": [float(alle[i].mean()) for i in terc], "mean_z_by_tercile": [float(allz[i].mean()) for i in terc]}
json.dump(out, open(os.path.join(HERE, "entropy_results.json"), "w"), indent=1)
print(json.dumps(out["entropy_nats_top100"], indent=1)); print(json.dumps(out["pooled_8_cells"], indent=1))
for k, v in out["detection_vs_entropy"].items(): print(k, "rho=%.2f" % v["spearman_entropy_vs_z200"], "TPR by tercile", [round(x, 2) for x in v["tpr200_by_entropy_tercile_low_mid_high"]])

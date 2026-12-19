"""E5: repeated-context policies x context window H (see PREREG.md). T=0.7, 200 tokens, m=30, 50 prompts x 3 seeds.
Usage:  python e5_policies.py --shard i/N      (generation; resumable)    |    python e5_policies.py --analyze
Reuses from earlier runs: policy 'none' (H=1,2 in e3_h; H=4 in full; H=8 in e3_ctrl) and unwatermarked texts (full)."""
import json, os, sys, time, math
import numpy as np
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_cache"))
import run_experiments as R
from synthid import generate, position_scores, score_prefix

T = float(os.environ.get("SYNTH_T", "0.7"))   # default 0.7 reproduces the original run; SYNTH_T=1.0 gives the T=1.0 replication
L, M, P, S = 200, 30, 50, 3
POLICIES = ["mask", "counts", "ngram"]
GEN_POLICIES = POLICIES + ([] if T == 0.7 else ["none"])   # at T!=0.7 the unmasked 'none' rows are generated here too (H=4 reused from full/)
HS = [1, 2, 4, 8]
MODE = {"none": "pair", "ngram": "pair", "mask": "ctx", "counts": "counts"}
here = os.path.dirname(os.path.abspath(__file__)); out = os.path.join(here, "e5" if T == 0.7 else f"e5_T{T}")
jid = lambda pol, H, s, p: f"pol_{pol}|T{T}|H{H}|m{M}|s{s}|p{p}|L{L}"


def jobs():
    return [(pol, H, s, p) for pol in GEN_POLICIES for H in HS for s in range(S) for p in range(P) if not (pol == "none" and H == 4)]


def gen(i, N):
    import torch
    torch.set_num_threads(max(1, 12 // N))
    from transformers import AutoTokenizer, AutoModelForCausalLM
    os.makedirs(out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("gpt2"); model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
    done = R.load_gens(out)
    mine = [j for k, j in enumerate(jobs()) if k % N == i and jid(*j) not in done]
    print(f"shard {i}/{N}: {len(mine)} to do", flush=True); t0 = time.time()
    with open(os.path.join(out, f"gens_{i}of{N}.jsonl"), "a") as fh:
        for n, (pol, H, s, p) in enumerate(mine):
            rng = np.random.default_rng([s, p, int(T * 100), H, M, 5, (POLICIES + ["none"]).index(pol)])
            new = generate(model, tok.encode(R.PROMPTS[p]), L, T, rng, True, R.key_for(s), H, M, policy=pol)
            fh.write(json.dumps({"id": jid(pol, H, s, p), "tokens": new}) + "\n"); fh.flush()
            print(f"{n+1}/{len(mine)} {jid(pol, H, s, p)} elapsed {time.time()-t0:.0f}s", flush=True)


def analyze():
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained("gpt2"); model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
    gens = {}
    for d in ("full", "e3_h", "e3_ctrl", os.path.basename(out)):
        gens.update(R.load_gens(os.path.join(here, d)))
    pids = [tok.encode(x) for x in R.PROMPTS]
    lens = [50, 100, 200]
    cache_ppl = {}

    def get(pol, H, s, p):
        if pol == "plain":
            return gens[R.job_id("plain", T, 0, 0, s, p, L)]
        if pol == "none":
            if H == 4 or T == 0.7:
                return gens[R.job_id("wm", T, H, M, s, p, L)]
            return gens[jid(pol, H, s, p)]
        return gens[jid(pol, H, s, p)]

    rows = []
    cfgs = [("plain", 4)] + [(pol, H) for pol in ["none"] + POLICIES for H in HS]
    plain_cache = {}
    for pol, H in cfgs:
        mode = MODE.get(pol, "pair")
        d4 = np.full((P, S), np.nan); lp = d4.copy()
        zz = {l: d4.copy() for l in lens}; nn = d4.copy()
        for s in range(S):
            for p in range(P):
                t = get(pol, H, s, p)
                g4 = [tuple(t[i:i + 4]) for i in range(len(t) - 3)]
                d4[p, s] = len(set(g4)) / len(g4)
                key = (pol, H, s, p)
                lp[p, s] = R.ppl_of(model, pids[p], t)
                if pol != "plain":
                    vals, valid = position_scores(t, R.key_for(s), H, M, mode)
                    for l in lens:
                        _, z, n = score_prefix(vals, valid, l, H, M)
                        zz[l][p, s] = z
                        if l == L:
                            nn[p, s] = n
        row = {"policy": pol, "H": H, "n": int(d4.size)}
        f = lambda a: [float(np.nanmean(a)), R.boot_ci(lambda i: np.nanmean(a[i]), P)]
        row["distinct4"] = f(d4)
        loops = int((d4 < 0.5).sum()); row["loop_rate"] = loops / d4.size; row["loop_ci"] = R.wilson(loops, d4.size)
        row["geo_ppl"] = [float(np.exp(np.nanmean(lp))), [float(np.exp(c)) for c in R.boot_ci(lambda i: np.nanmean(lp[i]), P)]]
        if pol != "plain":
            row["scored_positions_200"] = f(nn)
            row["mean_z_200"] = f(zz[200])
            row["tpr"] = {}; row["fpr"] = {}; row["auroc"] = {}
            # unwatermarked texts scored with the SAME detector config
            zp = {l: np.full((P, S), np.nan) for l in lens}
            for s in range(S):
                for p in range(P):
                    t = get("plain", 4, s, p)
                    vals, valid = position_scores(t, R.key_for(s), H, M, mode)
                    for l in lens:
                        zp[l][p, s] = score_prefix(vals, valid, l, H, M)[1]
            for l in lens:
                k = int((zz[l] > R.Z_THR).sum()); kf = int((zp[l] > R.Z_THR).sum())
                row["tpr"][l] = [k / zz[l].size, R.wilson(k, zz[l].size)]
                row["fpr"][l] = [kf / zp[l].size, R.wilson(kf, zp[l].size)]
                a = lambda idx, l=l: R.auroc(zz[l][idx].ravel()[~np.isnan(zz[l][idx].ravel())], zp[l][idx].ravel()[~np.isnan(zp[l][idx].ravel())])
                row["auroc"][l] = [R.auroc(zz[l].ravel(), zp[l].ravel()), R.boot_ci(a, P)]
        rows.append(row)
        print("done", pol, H, flush=True)
    json.dump({"T": T, "L": L, "m": M, "prompts": P, "seeds": S, "rows": rows}, open(os.path.join(out, "results.json"), "w"), indent=1)
    c = lambda v, d=3: f"{v[0]:.{d}f} [{v[1][0]:.{d}f}, {v[1][1]:.{d}f}]"
    md = [f"# E5: repeated-context policies x H (T={T}, {L} tokens, m={M}; n=150 texts per row; 95% CIs: prompt-cluster bootstrap for means/AUROC, Wilson for rates)\n",
          "FPR is measured on the same unwatermarked texts scored with each row's own detector config (n=150).\n",
          "| policy | H | distinct-4 | loop rate (d4<0.5) | geo PPL | scored pos @200 | TPR@50 | TPR@100 | TPR@200 | FPR@100 | FPR@200 | AUROC@100 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["policy"] == "plain":
            md.append(f"| plain | - | {c(r['distinct4'])} | {r['loop_rate']:.3f} {c([r['loop_rate'], r['loop_ci']])[5:]} | {c(r['geo_ppl'], 2)} | - | - | - | - | - | - | - |")
            continue
        t = r["tpr"]; fp = r["fpr"]
        md.append(f"| {r['policy']} | {r['H']} | {c(r['distinct4'])} | {r['loop_rate']:.3f} [{r['loop_ci'][0]:.3f}, {r['loop_ci'][1]:.3f}] | {c(r['geo_ppl'], 2)} | {c(r['scored_positions_200'], 0)} | "
                  f"{t[50][0]:.2f} | {t[100][0]:.2f} | {t[200][0]:.2f} | {fp[100][0]:.3f} | {fp[200][0]:.3f} | {c(r['auroc'][100])} |")
    open(os.path.join(out, "results.md"), "w").write("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    if "--analyze" in sys.argv:
        analyze()
    else:
        i, N = (int(x) for x in sys.argv[sys.argv.index("--shard") + 1].split("/"))
        gen(i, N)

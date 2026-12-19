"""Follow-up to E3: does the repetition / low-perplexity effect depend on the context window H?
T=0.7, 200 tokens, 50 prompts x 3 seeds, m=30. H=4 watermarked and all plain texts are reused from ./full.
New generations (H=1, H=2) are cached in ./e3_h/. Usage: python e3_repetition.py [--analyze]"""
import json, os, sys, time
import numpy as np
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_cache"))
import run_experiments as R
from synthid import generate

T, L, M, P, S = 0.7, 200, 30, 50, 3
HS = [1, 2, 4]
here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "e3_h")


def gen():
    from transformers import AutoTokenizer, AutoModelForCausalLM
    os.makedirs(out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("gpt2"); model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
    done = R.load_gens(out)
    t0 = time.time()
    with open(os.path.join(out, "gens_0of1.jsonl"), "a") as fh:
        for H in (1, 2):
            for s in range(S):
                for p in range(P):
                    gid = R.job_id("wm", T, H, M, s, p, L)
                    if gid in done:
                        continue
                    rng = np.random.default_rng([s, p, int(T * 100), H, M, 1])
                    new = generate(model, tok.encode(R.PROMPTS[p]), L, T, rng, True, R.key_for(s), H, M)
                    fh.write(json.dumps({"id": gid, "tokens": new}) + "\n"); fh.flush()
                    print(gid, f"elapsed {time.time()-t0:.0f}s", flush=True)


def analyze():
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained("gpt2"); model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
    gens = {**R.load_gens(os.path.join(here, "full")), **R.load_gens(out)}
    pids = [tok.encode(x) for x in R.PROMPTS]

    def metrics(idfn, H):
        d4 = np.full((P, S), np.nan); lp = d4.copy(); z = d4.copy(); npos = d4.copy()
        for s in range(S):
            for p in range(P):
                t = gens[idfn(s, p)]
                g = [tuple(t[i:i + 4]) for i in range(len(t) - 3)]
                d4[p, s] = len(set(g)) / len(g)
                lp[p, s] = R.ppl_of(model, pids[p], t)
                vals, valid = R.position_scores(t, R.key_for(s), H, M)
                _, z[p, s], npos[p, s] = R.score_prefix(vals, valid, L, H, M)
        return d4, lp, z, npos

    rows = []
    for name, idfn, H in [("plain", lambda s, p: R.job_id("plain", T, 0, 0, s, p, L), 4)] + \
            [(f"wm H={h}", (lambda h: lambda s, p: R.job_id("wm", T, h, M, s, p, L))(h), h) for h in HS]:
        d4, lp, z, npos = metrics(idfn, H)
        f = lambda a: [float(np.nanmean(a)), R.boot_ci(lambda i: np.nanmean(a[i]), P)]
        rows.append({"setting": name, "n": int(d4.size), "distinct4": f(d4), "geo_ppl": [float(np.exp(np.nanmean(lp))), [float(np.exp(c)) for c in R.boot_ci(lambda i: np.nanmean(lp[i]), P)]],
                     "mean_z": f(z), "scored_positions": f(npos), "tpr": float((z > R.Z_THR).mean()) if name != "plain" else None,
                     "fpr": float((z > R.Z_THR).mean()) if name == "plain" else None})
    json.dump({"T": T, "L": L, "m": M, "rows": rows}, open(os.path.join(out, "results.json"), "w"), indent=1)
    c = lambda v, d=3: f"{v[0]:.{d}f} [{v[1][0]:.{d}f}, {v[1][1]:.{d}f}]"
    md = [f"# E3 follow-up: repetition vs context window H (T={T}, {L} tokens, m={M}, n=150 texts per row; 95% prompt-cluster bootstrap CIs)\n",
          "| setting | distinct 4-gram frac | geo-mean PPL (GPT-2) | scored positions | mean z | rate z>2.326 |", "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['setting']} | {c(r['distinct4'])} | {c(r['geo_ppl'], 2)} | {c(r['scored_positions'], 0)} | {c(r['mean_z'], 2)} | {r['tpr'] if r['tpr'] is not None else r['fpr']:.3f} |")
    open(os.path.join(out, "results.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    if "--analyze" not in sys.argv:
        gen()
    analyze()

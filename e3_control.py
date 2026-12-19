"""Control for the E3 repetition finding (T=0.7, 200 tokens, m=30, 50 prompts x 3 seeds).
 - 'control fresh-key': tournament watermark with H=4 but a NEW random key at every step, so repeated contexts do not get
   repeated g-values. Text is not detectable (z is not meaningful and not reported).
 - 'wm H=8': normal watermark with a longer context window.
Plain and wm H=4 are reused from ./full; H=1,2 from ./e3_h."""
import json, os, sys, time
import numpy as np
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_cache"))
import run_experiments as R
from synthid import generate

T = float(os.environ.get("SYNTH_T", "0.7"))   # default 0.7 = original run. At SYNTH_T=1.0 only the fresh-key control is generated (sharded);
L, M, P, S = 200, 30, 50, 3                  # wm H=1,2,8 come from e5_T1.0 (policy 'none'), plain and wm H=4 from full/.
here = os.path.dirname(os.path.abspath(__file__)); out = os.path.join(here, "e3_ctrl" if T == 0.7 else f"e3_ctrl_T{T}")
E5DIR = os.path.join(here, "e5" if T == 0.7 else f"e5_T{T}")
def wm_id(H, s, p):
    return R.job_id("wm", T, H, M, s, p, L) if (T == 0.7 or H == 4) else f"pol_none|T{T}|H{H}|m{M}|s{s}|p{p}|L{L}"
ctrl_id = lambda s, p: f"ctrl_freshkey|T{T}|H4|m{M}|s{s}|p{p}|L{L}"


def gen(i=0, N=1):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    os.makedirs(out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("gpt2"); model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
    done = R.load_gens(out); t0 = time.time()
    with open(os.path.join(out, f"gens_{i}of{N}.jsonl"), "a") as fh:
        for kind in (("ctrl", "h8") if T == 0.7 else ("ctrl",)):
            for s in range(S):
                for p in range(P):
                    if (s * P + p) % N != i:
                        continue
                    gid = ctrl_id(s, p) if kind == "ctrl" else R.job_id("wm", T, 8, M, s, p, L)
                    if gid in done:
                        continue
                    H = 4 if kind == "ctrl" else 8
                    rng = np.random.default_rng([s, p, int(T * 100), H, M, 1 if kind == "h8" else 2])
                    fk = np.random.default_rng([s, p, 99]) if kind == "ctrl" else None
                    new = generate(model, tok.encode(R.PROMPTS[p]), L, T, rng, True, R.key_for(s), H, M, fresh_key_rng=fk)
                    fh.write(json.dumps({"id": gid, "tokens": new}) + "\n"); fh.flush()
                    print(gid, f"elapsed {time.time()-t0:.0f}s", flush=True)


def analyze():
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained("gpt2"); model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
    gens = {**R.load_gens(os.path.join(here, "full")), **R.load_gens(os.path.join(here, "e3_h")), **R.load_gens(E5DIR), **R.load_gens(out)}
    pids = [tok.encode(x) for x in R.PROMPTS]
    rows = []
    specs = [("plain", lambda s, p: R.job_id("plain", T, 0, 0, s, p, L), 4, False),
             ("wm H=1", lambda s, p: wm_id(1, s, p), 1, True),
             ("wm H=2", lambda s, p: wm_id(2, s, p), 2, True),
             ("wm H=4", lambda s, p: wm_id(4, s, p), 4, True),
             ("wm H=8", lambda s, p: wm_id(8, s, p), 8, True),
             ("CONTROL fresh key/step (H=4)", ctrl_id, 4, False)]
    for name, idfn, H, det in specs:
        d4 = np.full((P, S), np.nan); lp = d4.copy(); z = d4.copy()
        for s in range(S):
            for p in range(P):
                t = gens[idfn(s, p)]
                g = [tuple(t[i:i + 4]) for i in range(len(t) - 3)]
                d4[p, s] = len(set(g)) / len(g); lp[p, s] = R.ppl_of(model, pids[p], t)
                if det:
                    vals, valid = R.position_scores(t, R.key_for(s), H, M)
                    z[p, s] = R.score_prefix(vals, valid, L, H, M)[1]
        f = lambda a: [float(np.nanmean(a)), R.boot_ci(lambda i: np.nanmean(a[i]), P)]
        rows.append({"setting": name, "n": int(d4.size), "distinct4": f(d4),
                     "geo_ppl": [float(np.exp(np.nanmean(lp))), [float(np.exp(c)) for c in R.boot_ci(lambda i: np.nanmean(lp[i]), P)]],
                     "mean_z": f(z) if det else None, "tpr": float((z > R.Z_THR).mean()) if det else None})
    json.dump({"T": T, "L": L, "m": M, "rows": rows}, open(os.path.join(out, "results.json"), "w"), indent=1)
    c = lambda v, d=3: f"{v[0]:.{d}f} [{v[1][0]:.{d}f}, {v[1][1]:.{d}f}]"
    md = [f"# E3 control (T={T}, {L} tokens, m={M}, n=150 per row, 95% prompt-cluster bootstrap CIs)\n",
          "| setting | distinct 4-gram frac | geo-mean PPL (GPT-2) | mean z (own key/H) | rate z>2.326 |", "|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['setting']} | {c(r['distinct4'])} | {c(r['geo_ppl'], 2)} | {c(r['mean_z'], 2) if r['mean_z'] else 'n/a'} | {'%.3f' % r['tpr'] if r['tpr'] is not None else 'n/a'} |")
    open(os.path.join(out, "results.md"), "w").write("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    if "--analyze" not in sys.argv:
        if "--shard" in sys.argv:
            i, N = (int(x) for x in sys.argv[sys.argv.index("--shard") + 1].split("/")); gen(i, N); sys.exit()
        gen()
    analyze()

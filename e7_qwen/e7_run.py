"""E7 generation (resume-safe). Usage: python e7_run.py --smoke | --run   (use ../.venv? NO: use e7_qwen/.venv, it has mlx-lm)
Smoke: 3 prompts, 1 seed, 50 tokens, H=4 (plain, none, mask). Full: 10 prompts x 3 seeds, 200 tokens, T=0.7, top-k=100."""
import sys, time, json, os
from e7_lib import *
SMOKE = "--smoke" in sys.argv
P = 3 if SMOKE else 10                      # first P prompts of the project's 50-prompt list
S = 1 if SMOKE else 3
NEW = 50 if SMOKE else L
OUT = os.path.join(HERE, "smoke" if SMOKE else "gens"); os.makedirs(OUT, exist_ok=True)
CELLS = ([("plain", 0)] + [("none", H) for H in (1, 2, 4, 8)] + [("mask", H) for H in (1, 2, 4, 8)] + [("ctrl", H) for H in (1, 2, 4)]) if not SMOKE else \
        [("plain", 0), ("none", 4), ("mask", 4)]
jid = lambda cell, H, s, p: f"e7|{cell}|H{H}|T{T}|k{TOPK}|m{M}|s{s}|p{p}|L{NEW}"
MODEL_PATH = os.path.join(HERE, "model")

if __name__ == "__main__":
    from mlx_lm import load
    t0 = time.time(); model, tok = load(MODEL_PATH); eos = eos_ids(tok)
    print(f"loaded {MODEL_ID} in {time.time()-t0:.0f}s; eos ids suppressed: {eos}; peak mem {peak_gb():.2f} GB", flush=True)
    done = R.load_gens(OUT)
    todo = [(c, H, s, p) for s in range(S) for p in range(P) for (c, H) in CELLS if jid(c, H, s, p) not in done]
    print(f"{len(todo)} texts to do ({len(done)} cached)", flush=True)
    toks = 0; t_all = time.time()
    with open(os.path.join(OUT, "gens_0of1.jsonl"), "a") as fh:
        for n, (c, H, s, p) in enumerate(todo):
            pid = tok.encode(R.PROMPTS[p])
            rng = np.random.default_rng([s, p, int(T * 100), H, M, 7, [x[0] for x in CELLS].index(c)])
            fk = np.random.default_rng([s, p, 99, H]) if c == "ctrl" else None
            t1 = time.time()
            new, t_wm = generate_mlx(model, pid, NEW, rng, wm=(c != "plain"), key=R.key_for(s), H=max(H, 1) if c != "plain" else 4,
                                      policy="mask" if c == "mask" else "none", fresh_key_rng=fk, eos=eos)
            sec = time.time() - t1; nll = ppl_mlx(model, pid, new); toks += len(new)
            fh.write(json.dumps({"id": jid(c, H, s, p), "tokens": new, "prompt_len": len(pid), "sec": sec, "t_wm_sec": t_wm, "nll": nll}) + "\n"); fh.flush()
            print(f"{n+1}/{len(todo)} {jid(c, H, s, p)} {sec:.1f}s ({1e3*sec/len(new):.0f} ms/token, watermark part {1e3*t_wm/len(new):.2f} ms/token) peak {peak_gb():.2f} GB elapsed {time.time()-t_all:.0f}s", flush=True)

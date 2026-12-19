"""False-positive rate on human text (two Gutenberg books, 100-token chunks) for every detector config used in E5.
Same chunks under 3 keys (not independent). Usage: python e6_policies.py"""
import glob, json, os
import numpy as np
from multiprocessing import Pool
import run_experiments as R
from synthid import position_scores, score_prefix
here = os.path.dirname(os.path.abspath(__file__))
M = 30
CFGS = [("pair", H) for H in (1, 2, 4, 8)] + [("ctx", H) for H in (1, 2, 4, 8)] + [("counts", H) for H in (1, 2, 4, 8)]

def work(args):
    (mode, H), chunks = args
    zs = []
    for s in range(3):
        for c in chunks:
            vals, valid = position_scores(c, R.key_for(s), H, M, mode)
            zs.append(score_prefix(vals, valid, len(c), H, M)[1])
    zs = np.array(zs); k = int((zs > R.Z_THR).sum())
    return {"mode": mode, "H": H, "n_scores": int(zs.size), "fpr": k / zs.size, "fpr_ci": R.wilson(k, zs.size), "z_mean": float(zs.mean()), "z_sd": float(zs.std(ddof=1))}

if __name__ == "__main__":
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    chunks = []
    for f in sorted(glob.glob(os.path.join(here, "human", "*.txt"))):
        ids = tok.encode(open(f, encoding="utf-8", errors="ignore").read())
        chunks += [ids[i:i + 100] for i in range(0, len(ids) - 99, 100)]
    print("chunks", len(chunks), flush=True)
    with Pool(10) as p:
        rows = p.map(work, [(c, chunks) for c in CFGS])
    json.dump({"n_chunks": len(chunks), "rows": rows}, open(os.path.join(here, "e5", "human_fpr.json"), "w"), indent=1)
    md = [f"# False positives on human text (2 Gutenberg books, {len(chunks)} chunks x 3 keys = {len(chunks)*3} scores per row; scores not independent; 19th-century fiction)\n",
          "| detector mode | H | FPR (z>2.326) [Wilson 95%] | mean z | sd z |", "|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['mode']} | {r['H']} | {r['fpr']:.4f} [{r['fpr_ci'][0]:.4f}, {r['fpr_ci'][1]:.4f}] | {r['z_mean']:.2f} | {r['z_sd']:.2f} |")
    open(os.path.join(here, "e5", "human_fpr.md"), "w").write("\n".join(md) + "\n"); print("\n".join(md))

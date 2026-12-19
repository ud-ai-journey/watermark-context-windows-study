"""Re-analysis of the human-text FPR check with chunk-cluster bootstrap CIs (the 3 keys score the SAME chunks, so the 10,401 scores
are not independent). Same chunks/keys/configs as e6_policies.py; writes e5/human_fpr_cluster.md|json. 100-token non-overlapping chunks."""
import glob, json, os
import numpy as np
from multiprocessing import Pool
import run_experiments as R
from synthid import position_scores, score_prefix
import e6_policies as E6
here = os.path.dirname(os.path.abspath(__file__))

def work(args):
    (mode, H), chunks = args
    ex = np.zeros((len(chunks), 3), bool)
    for s in range(3):
        for j, c in enumerate(chunks):
            vals, valid = position_scores(c, R.key_for(s), H, E6.M, mode)
            ex[j, s] = score_prefix(vals, valid, len(c), H, E6.M)[1] > R.Z_THR
    return mode, H, ex

if __name__ == "__main__":
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    chunks, book = [], []
    for bi, f in enumerate(sorted(glob.glob(os.path.join(here, "human", "*.txt")))):
        ids = tok.encode(open(f, encoding="utf-8", errors="ignore").read())
        cs = [ids[i:i + 100] for i in range(0, len(ids) - 99, 100)]; chunks += cs; book += [bi] * len(cs)
    n = len(chunks); print("chunks", n, flush=True)
    with Pool(10) as p:
        res = p.map(work, [(c, chunks) for c in E6.CFGS])
    rng = np.random.default_rng(12345); idx = rng.integers(0, n, (1000, n))
    rows = []
    for mode, H, ex in res:
        per_chunk = ex.mean(1)                       # fraction of the 3 keys exceeding, per chunk
        boot = per_chunk[idx].mean(1)
        k_any = int(ex.any(1).sum())
        rows.append({"mode": mode, "H": H, "n_chunks": n, "n_scores": int(ex.size), "fpr_pooled": float(ex.mean()),
                     "cluster_ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                     "wilson_at_n_chunks": R.wilson(int(round(ex.mean() * n)), n), "wilson_at_n_scores_(too_narrow)": R.wilson(int(ex.sum()), int(ex.size)),
                     "per_key": [float(ex[:, s].mean()) for s in range(3)], "per_book": [float(ex[np.array(book) == b].mean()) for b in (0, 1)]})
    json.dump({"n_chunks": n, "chunk_len": 100, "rows": rows}, open(os.path.join(here, "e5", "human_fpr_cluster.json"), "w"), indent=1)
    md = [f"# Human-text FPR with chunk-cluster bootstrap CIs ({n} non-overlapping 100-token chunks, 3 keys on the same chunks; 1000 resamples of chunks)\n",
          "| mode | H | pooled FPR | cluster-bootstrap 95% CI | Wilson at n=chunks (3467) | Wilson at n=scores (10401, too narrow) | per-key FPR | per-book FPR |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['mode']} | {r['H']} | {r['fpr_pooled']:.4f} | [{r['cluster_ci'][0]:.4f}, {r['cluster_ci'][1]:.4f}] | [{r['wilson_at_n_chunks'][0]:.4f}, {r['wilson_at_n_chunks'][1]:.4f}] | "
                  f"[{r['wilson_at_n_scores_(too_narrow)'][0]:.4f}, {r['wilson_at_n_scores_(too_narrow)'][1]:.4f}] | {'/'.join('%.4f' % x for x in r['per_key'])} | {'/'.join('%.4f' % x for x in r['per_book'])} |")
    open(os.path.join(here, "e5", "human_fpr_cluster.md"), "w").write("\n".join(md) + "\n"); print("\n".join(md))

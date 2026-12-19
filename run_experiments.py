"""Experiments E1-E4, E6-lite for the SynthID-Text-style reproduction (GPT-2 small).

Usage:
  python run_experiments.py --smoke                       # 3 prompts, 1 seed, outputs in ./smoke/
  python run_experiments.py --generate --shard 0/3        # generation only (resumable), shard i of N
  python run_experiments.py --analyze                     # analysis from cached generations
  python run_experiments.py                               # generate (single process) + analyze
"""
import argparse, glob, json, math, os, sys, time
import numpy as np

os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_cache"))
from synthid import generate, position_scores, score_prefix, splitmix64, MASK64

Z_THR = 2.326
TEMPS = [0.5, 0.7, 1.0]
LENGTHS = [25, 50, 100, 200]
E2_CONFIGS = [(1, 30), (2, 30), (4, 10), (4, 20)]  # (H, m); (4,30) is the E1 default, reused from E1 T=1.0
RATES = [0.05, 0.10, 0.20, 0.30]
DEF_H, DEF_M = 4, 30

PROMPTS = [
    "The history of the Roman Empire began", "In a small village near the mountains,",
    "Scientists announced today that", "The best way to learn a new language is",
    "When I opened the old wooden box, I found", "The economy of the region has",
    "Once upon a time, a young fox", "To make a good cup of coffee, you should",
    "The new smartphone features a", "Climate change is affecting the way",
    "My grandmother used to tell me that", "The football match ended with",
    "In the early morning, the city was", "A recent study of sleep suggests",
    "The detective looked at the letter and", "Learning to play the piano requires",
    "The river flowed slowly past the", "Many people believe that the internet",
    "On the first day of school, the teacher", "The recipe calls for two cups of",
    "During the war, the town was", "The museum's newest exhibit shows",
    "I have always wondered why the sky", "The company reported strong earnings after",
    "He walked into the room and noticed", "The principle of supply and demand states",
    "Deep in the forest there lived", "The spacecraft will travel to the moon",
    "Public transport in large cities can", "The old lighthouse stood at the edge of",
    "Researchers have developed a new method for", "She opened her laptop and began to",
    "The garden was full of", "A healthy diet usually includes",
    "The committee met on Tuesday to discuss", "Long ago, the people of the valley",
    "The programming language was designed to", "It was the coldest winter in",
    "The author's latest novel tells the story of", "Electric cars are becoming more",
    "At the market, the farmer sold", "The president said in a speech that",
    "Photosynthesis is the process by which", "The train arrived late because",
    "Children often learn best when", "The mountain trail was steep and",
    "A good teacher should always", "The ocean covers most of the",
    "After years of hard work, the team", "The telescope revealed a distant",
]
assert len(PROMPTS) == 50


def key_for(seed):
    return int(splitmix64(np.uint64(seed + 1))) & MASK64


def job_id(kind, T, H, m, seed, pi, L):
    return f"{kind}|T{T}|H{H}|m{m}|s{seed}|p{pi}|L{L}" if kind == "wm" else f"plain|T{T}|s{seed}|p{pi}|L{L}"


def build_jobs(P, S):
    jobs = []
    for T in TEMPS:
        for s in range(S):
            for p in range(P):
                jobs.append(("wm", T, DEF_H, DEF_M, s, p, 200))
                jobs.append(("plain", T, 0, 0, s, p, 200))
    for (H, m) in E2_CONFIGS:
        for s in range(S):
            for p in range(P):
                jobs.append(("wm", 1.0, H, m, s, p, 100))
    return jobs


def load_gens(outdir):
    g = {}
    for f in glob.glob(os.path.join(outdir, "gens_*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            g[r["id"]] = r["tokens"]
    return g


def run_generation(outdir, P, S, shard):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    os.makedirs(outdir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
    i, N = shard
    done = load_gens(outdir)
    jobs = [j for k, j in enumerate(build_jobs(P, S)) if k % N == i]
    todo = [j for j in jobs if job_id(*j) not in done]
    print(f"[gen shard {i}/{N}] {len(jobs)} jobs, {len(todo)} to do", flush=True)
    t0 = time.time()
    with open(os.path.join(outdir, f"gens_{i}of{N}.jsonl"), "a") as fh:
        for n, (kind, T, H, m, s, p, L) in enumerate(todo):
            ids = tok.encode(PROMPTS[p])
            rng = np.random.default_rng([s, p, int(T * 100), H, m, 1 if kind == "wm" else 0])
            ts = time.time()
            out = generate(model, ids, L, T, rng, watermark=(kind == "wm"),
                           key=key_for(s), H=H or DEF_H, m=m or DEF_M)
            fh.write(json.dumps({"id": job_id(kind, T, H, m, s, p, L), "tokens": out}) + "\n")
            fh.flush()
            print(f"  {n+1}/{len(todo)} {job_id(kind, T, H, m, s, p, L)} {time.time()-ts:.1f}s "
                  f"(elapsed {time.time()-t0:.0f}s)", flush=True)
    print(f"[gen shard {i}/{N}] done in {time.time()-t0:.0f}s", flush=True)


# ---------------- statistics ----------------
def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def auroc(a, b):
    a = np.asarray(a)[:, None]; b = np.asarray(b)[None, :]
    return float(((a > b).sum() + 0.5 * (a == b).sum()) / (a.size * b.size) * 1.0) if a.size and b.size else float("nan")


def boot_ci(stat, P, reps=1000, seed=0):
    """cluster (by prompt) bootstrap percentile CI; stat takes an index array over prompts."""
    rng = np.random.default_rng(seed)
    vals = [stat(rng.integers(0, P, P)) for _ in range(reps)]
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def score_texts(gens, kind, T, H, m, S, P, L_full, lengths, score_H, score_m, key_seeds=None):
    """returns {L: dict(z[P,S], mean[P,S], n[P,S])} scoring each text with its own seed's key."""
    out = {L: {k: np.full((P, S), np.nan) for k in ("z", "mean", "n")} for L in lengths}
    for s in range(S):
        for p in range(P):
            gid = job_id(kind, T, H, m, s, p, L_full)
            if gid not in gens:
                continue
            vals, valid = position_scores(gens[gid], key_for(s), score_H, score_m)
            for L in lengths:
                mean, z, n = score_prefix(vals, valid, L, score_H, score_m)
                out[L]["z"][p, s] = z
                out[L]["mean"][p, s] = mean; out[L]["n"][p, s] = n
    return out


def summarize(zw, zp, P, meanw=None, nw=None):
    zwf, zpf = zw[~np.isnan(zw)], zp[~np.isnan(zp)]
    row = {"n_wm": int(zwf.size), "n_plain": int(zpf.size)}
    k = int((zwf > Z_THR).sum()); kf = int((zpf > Z_THR).sum())
    row["tpr"] = k / max(1, zwf.size); row["tpr_ci"] = wilson(k, zwf.size)
    row["fpr"] = kf / max(1, zpf.size); row["fpr_ci"] = wilson(kf, zpf.size)
    row["auroc"] = auroc(zwf, zpf)

    def st(idx):
        return auroc(zw[idx].ravel()[~np.isnan(zw[idx].ravel())], zp[idx].ravel()[~np.isnan(zp[idx].ravel())])
    row["auroc_ci"] = boot_ci(st, P)
    row["z_wm_mean"] = float(zwf.mean()); row["z_wm_mean_ci"] = boot_ci(lambda i: np.nanmean(zw[i]), P)
    row["z_plain_mean"] = float(zpf.mean()); row["z_plain_sd"] = float(zpf.std(ddof=1)) if zpf.size > 1 else float("nan")
    if meanw is not None:
        row["score_mean_wm"] = float(np.nanmean(meanw))
        row["mean_scored_positions"] = float(np.nanmean(nw))
    return row


def ppl_of(model, prompt_ids, new_ids):
    import torch
    with torch.inference_mode():
        x = torch.tensor([prompt_ids + new_ids])
        lg = model(x).logits[0].double()
        lp = torch.log_softmax(lg[len(prompt_ids) - 1:-1], -1)
        nll = -lp[torch.arange(len(new_ids)), torch.tensor(new_ids)]
    return float(nll.mean())


def analyze(outdir, P, S):
    gens = load_gens(outdir)
    res = {"config": {"prompts": P, "seeds": S, "z_threshold": Z_THR, "temps": TEMPS, "lengths": LENGTHS,
                      "default_H": DEF_H, "default_m": DEF_M, "model": "gpt2",
                      "ci_note": "AUROC and mean-z: 95% percentile cluster bootstrap over prompts (1000 resamples); TPR/FPR: Wilson 95% treating texts as independent (texts sharing a prompt are correlated, so these may be somewhat optimistic)."},
           "E1": [], "E2": [], "E3": [], "E4": [], "E6": None}
    # ---- E1
    for T in TEMPS:
        sw = score_texts(gens, "wm", T, DEF_H, DEF_M, S, P, 200, LENGTHS, DEF_H, DEF_M)
        sp = score_texts(gens, "plain", T, 0, 0, S, P, 200, LENGTHS, DEF_H, DEF_M)
        for L in LENGTHS:
            r = summarize(sw[L]["z"], sp[L]["z"], P, sw[L]["mean"], sw[L]["n"])
            r.update(T=T, L=L); res["E1"].append(r)
    # ---- E2 (T=1.0, L=100)
    for (H, m) in [(DEF_H, DEF_M)] + E2_CONFIGS:
        if (H, m) == (DEF_H, DEF_M):
            sw = score_texts(gens, "wm", 1.0, DEF_H, DEF_M, S, P, 200, [100], H, m)[100]
            src = "prefix of E1 200-token texts"
        else:
            sw = score_texts(gens, "wm", 1.0, H, m, S, P, 100, [100], H, m)[100]
            src = "separate 100-token generations"
        spx = score_texts(gens, "plain", 1.0, 0, 0, S, P, 200, [100], H, m)[100]
        r = summarize(sw["z"], spx["z"], P, sw["mean"], sw["n"]); r.update(H=H, m=m, source=src, T=1.0, L=100)
        res["E2"].append(r)
    # ---- E3 perplexity (needs the model)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained("gpt2"); model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
    pids = [tok.encode(x) for x in PROMPTS]
    for T in TEMPS:
        row = {"T": T, "L": 200}
        lp = {}
        for kind in ("wm", "plain"):
            arr = np.full((P, S), np.nan)
            for s in range(S):
                for p in range(P):
                    gid = job_id(kind, T, DEF_H, DEF_M, s, p, 200)
                    if gid in gens:
                        arr[p, s] = ppl_of(model, pids[p], gens[gid])
            lp[kind] = arr
            f = arr[~np.isnan(arr)]
            row[kind] = {"n": int(f.size), "mean_logppl": float(f.mean()), "geo_mean_ppl": float(np.exp(f.mean())),
                         "median_ppl": float(np.exp(np.median(f))), "mean_ppl": float(np.exp(f).mean()),
                         "mean_logppl_ci": boot_ci(lambda i, a=arr: np.nanmean(a[i]), P)}
        row["diff_mean_logppl_wm_minus_plain"] = row["wm"]["mean_logppl"] - row["plain"]["mean_logppl"]
        row["diff_ci"] = boot_ci(lambda i: np.nanmean(lp["wm"][i]) - np.nanmean(lp["plain"][i]), P)
        res["E3"].append(row)
    # ---- E4 robustness
    base_plain = score_texts(gens, "plain", 1.0, 0, 0, S, P, 200, [200], DEF_H, DEF_M)[200]["z"]
    V = 50257
    for mode in ("substitute", "delete"):
        for rate in [0.0] + RATES:
            zw = np.full((P, S), np.nan)
            for s in range(S):
                for p in range(P):
                    gid = job_id("wm", 1.0, DEF_H, DEF_M, s, p, 200)
                    if gid not in gens:
                        continue
                    t = list(gens[gid]); k = int(round(rate * len(t)))
                    rng = np.random.default_rng([s, p, int(rate * 100), 7 if mode == "delete" else 3])
                    pos = rng.choice(len(t), size=k, replace=False) if k else []
                    if mode == "substitute":
                        for q in pos:
                            t[q] = int(rng.integers(0, V))
                    else:
                        drop = set(int(q) for q in pos); t = [x for i, x in enumerate(t) if i not in drop]
                    vals, valid = position_scores(t, key_for(s), DEF_H, DEF_M)
                    zw[p, s] = score_prefix(vals, valid, len(t), DEF_H, DEF_M)[1]
            r = summarize(zw, base_plain, P); r.update(mode=mode, rate=rate, T=1.0, L=200)
            res["E4"].append(r)
    # ---- E6-lite
    hf = sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "human", "*.txt")))
    if not hf:
        res["E6"] = {"status": "not run: no .txt files in ./human/"}
    else:
        chunks = []
        for f in hf:
            ids = tok.encode(open(f, encoding="utf-8", errors="ignore").read())
            chunks += [(os.path.basename(f), ids[i:i + 100]) for i in range(0, len(ids) - 99, 100)]
        zs = []
        for s in range(S):
            for _, c in chunks:
                vals, valid = position_scores(c, key_for(s), DEF_H, DEF_M)
                zs.append(score_prefix(vals, valid, len(c), DEF_H, DEF_M)[1])
        zs = np.array(zs); k = int((zs > Z_THR).sum())
        res["E6"] = {"files": [os.path.basename(f) for f in hf], "n_chunks": len(chunks), "n_keys": S,
                     "n_scores": int(zs.size), "fpr": k / zs.size, "fpr_ci": wilson(k, zs.size),
                     "z_mean": float(zs.mean()), "z_sd": float(zs.std(ddof=1)) if zs.size > 1 else None,
                     "note": "same chunks scored under several keys; scores are not independent across keys. Chunks from one file are also correlated."}
    json.dump(res, open(os.path.join(outdir, "results.json"), "w"), indent=1)
    write_md(res, os.path.join(outdir, "results.md"))
    return res


def f2(x, d=3):
    return f"{x:.{d}f}"


def ci(c, d=3):
    return f"[{c[0]:.{d}f}, {c[1]:.{d}f}]"


def write_md(r, path):
    c = r["config"]; L = []
    L.append(f"# Results (GPT-2 small; {c['prompts']} prompts x {c['seeds']} seeds)\n")
    L.append(f"{c['ci_note']} z threshold = {Z_THR}. n = number of texts (n_wm / n_plain). Unwatermarked texts are scored with the same key as the watermarked text of the same seed.\n")
    L.append("## E1 detectability vs length (H=4, m=30)\n")
    L.append("| T | tokens | n_wm/n_plain | mean scored pos | AUROC [95% CI] | TPR@z>2.326 [CI] | FPR (unwm) [CI] | mean z wm [CI] | mean z / sd unwm |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for x in r["E1"]:
        L.append(f"| {x['T']} | {x['L']} | {x['n_wm']}/{x['n_plain']} | {x['mean_scored_positions']:.0f} | {f2(x['auroc'])} {ci(x['auroc_ci'])} | {f2(x['tpr'])} {ci(x['tpr_ci'])} | {f2(x['fpr'])} {ci(x['fpr_ci'])} | {x['z_wm_mean']:.2f} {ci(x['z_wm_mean_ci'],2)} | {x['z_plain_mean']:.2f} / {x['z_plain_sd']:.2f} |")
    L.append("\n## E2 context window H and layers m (T=1.0, 100 tokens)\n")
    L.append("| H | m | n_wm/n_plain | AUROC [CI] | TPR [CI] | FPR [CI] | mean z wm [CI] | mean per-token score | source |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for x in r["E2"]:
        L.append(f"| {x['H']} | {x['m']} | {x['n_wm']}/{x['n_plain']} | {f2(x['auroc'])} {ci(x['auroc_ci'])} | {f2(x['tpr'])} {ci(x['tpr_ci'])} | {f2(x['fpr'])} {ci(x['fpr_ci'])} | {x['z_wm_mean']:.2f} {ci(x['z_wm_mean_ci'],2)} | {x['score_mean_wm']:.3f} | {x['source']} |")
    L.append("\n## E3 perplexity of 200-token continuations (scored by the same GPT-2 that generated them: biased, limitation)\n")
    L.append("| T | n wm/plain | geo-mean PPL wm [CI of mean log-ppl] | geo-mean PPL plain [CI] | median PPL wm / plain | mean log-ppl diff (wm - plain) [CI] |")
    L.append("|---|---|---|---|---|---|")
    for x in r["E3"]:
        w, p = x["wm"], x["plain"]
        L.append(f"| {x['T']} | {w['n']}/{p['n']} | {w['geo_mean_ppl']:.2f} {ci(w['mean_logppl_ci'],3)} | {p['geo_mean_ppl']:.2f} {ci(p['mean_logppl_ci'],3)} | {w['median_ppl']:.2f} / {p['median_ppl']:.2f} | {x['diff_mean_logppl_wm_minus_plain']:.3f} {ci(x['diff_ci'])} |")
    L.append("\n## E4 token-level edits on watermarked 200-token texts (T=1.0; stand-in for paraphrase, not a real paraphrase)\n")
    L.append("| edit | rate | n_wm/n_plain | TPR@z>2.326 [CI] | AUROC vs unedited unwm [CI] | mean z [CI] |")
    L.append("|---|---|---|---|---|---|")
    for x in r["E4"]:
        L.append(f"| {x['mode']} | {x['rate']:.2f} | {x['n_wm']}/{x['n_plain']} | {f2(x['tpr'])} {ci(x['tpr_ci'])} | {f2(x['auroc'])} {ci(x['auroc_ci'])} | {x['z_wm_mean']:.2f} {ci(x['z_wm_mean_ci'],2)} |")
    L.append("\n## E6-lite false positives on human text\n")
    e = r["E6"]
    if "status" in e:
        L.append(e["status"])
    else:
        L.append(f"files={e['files']}, chunks={e['n_chunks']}, keys={e['n_keys']}, scores={e['n_scores']}: FPR={e['fpr']:.4f} {ci(e['fpr_ci'],4)}; mean z={e['z_mean']:.2f}, sd={e['z_sd']}. {e['note']}")
    open(path, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--prompts", type=int, default=50)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="full")
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    P, S, out = (3, 1, "smoke") if a.smoke else (a.prompts, a.seeds, a.out)
    outdir = os.path.join(here, out)
    sh = tuple(int(x) for x in a.shard.split("/"))
    t0 = time.time()
    if a.analyze:
        analyze(outdir, P, S)
    else:
        run_generation(outdir, P, S, sh)
        if not a.generate:
            analyze(outdir, P, S)
    print(f"total {time.time()-t0:.0f}s", flush=True)

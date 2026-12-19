"""Comparison with the Hugging Face SynthID-Text implementation (transformers 4.57.6, SynthIDTextWatermarkingConfig).
GPT-2 small, T=0.7, top_k disabled, top_p=1, 200 new tokens (EOS suppressed via min_new_tokens), 50 prompts x 3 seeds.
HF ngram_len = H+1 (context = H tokens). Variants: masked (context_history_size=1024, HF default = repeated-context masking)
and near-unmasked (context_history_size=1). Detection = plain mean g-score with HF's own g-values (NOT Bayesian), z as elsewhere.
Usage: python hf_compare.py --smoke | --shard i/N | --analyze"""
import json, os, sys, time
import numpy as np
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_cache"))
import run_experiments as R

T = float(os.environ.get("SYNTH_T", "0.7"))   # default 0.7 = original run; SYNTH_T=1.0 = replication
L, M, P, S = 200, 30, 50, 3
HS = [1, 2, 4, 8]
VARIANTS = {"hf_masked": 1024, "hf_unmasked": 1}
here = os.path.dirname(os.path.abspath(__file__))
SMOKE = "--smoke" in sys.argv
sfx = "" if T == 0.7 else f"_T{T}"
out = os.path.join(here, ("hf_smoke" if SMOKE else "hf_cmp") + sfx)
E5DIR = "e5" + sfx
if SMOKE:
    P, S = 3, 1
keys_for = lambda s: [int(x) for x in np.random.default_rng(1000 + s).integers(1, 10 ** 6, M)]
jid = lambda v, H, s, p: f"{v}|T{T}|H{H}|m{M}|s{s}|p{p}|L{L}"
jobs = lambda: [(v, H, s, p) for v in VARIANTS for H in HS for s in range(S) for p in range(P)] + [("hf_plain", 0, s, p) for s in range(S) for p in range(P)]


def gen(i, N):
    import torch
    torch.set_num_threads(max(1, 12 // N))
    from transformers import AutoTokenizer, AutoModelForCausalLM, SynthIDTextWatermarkingConfig
    os.makedirs(out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("gpt2"); model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
    done = R.load_gens(out)
    mine = [j for k, j in enumerate(jobs()) if k % N == i and jid(*j) not in done]
    print(f"shard {i}/{N}: {len(mine)} to do", flush=True); t0 = time.time()
    with open(os.path.join(out, f"gens_{i}of{N}.jsonl"), "a") as fh:
        for n, (v, H, s, p) in enumerate(mine):
            ids = tok.encode(R.PROMPTS[p])
            cfg = None if v == "hf_plain" else SynthIDTextWatermarkingConfig(ngram_len=H + 1, keys=keys_for(s), context_history_size=VARIANTS[v])
            torch.manual_seed(10_000 * s + p)
            o = model.generate(torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.long), watermarking_config=cfg,
                               do_sample=True, temperature=T, top_k=0, top_p=1.0, max_new_tokens=L, min_new_tokens=L,
                               pad_token_id=50256, eos_token_id=50256)
            new = o[0, len(ids):].tolist()
            assert len(new) == L and 50256 not in new, (len(new), 50256 in new)
            fh.write(json.dumps({"id": jid(v, H, s, p), "tokens": new}) + "\n"); fh.flush()
            print(f"{n+1}/{len(mine)} {jid(v, H, s, p)} elapsed {time.time()-t0:.0f}s", flush=True)


def hf_scores(tokens, s, H, v):
    """per-position mean-g and validity under HF g-values; masked variant uses HF's context repetition mask, unmasked uses (ctx,token) pair mask."""
    import torch
    from transformers.generation.logits_process import SynthIDTextWatermarkLogitsProcessor as W
    proc = W(ngram_len=H + 1, keys=keys_for(s), sampling_table_size=65536, sampling_table_seed=0,
             context_history_size=VARIANTS[v], device=torch.device("cpu"))
    ids = torch.tensor([tokens])
    g = proc.compute_g_values(ids)[0].double().mean(-1).numpy()      # positions H..L-1
    if v == "hf_masked":
        valid = proc.compute_context_repetition_mask(ids)[0].numpy().astype(bool)
    else:
        seen, valid = set(), []
        for i in range(H, len(tokens)):
            pr = (tuple(tokens[i - H:i]), tokens[i]); valid.append(pr not in seen); seen.add(pr)
        valid = np.array(valid)
    vals = np.full(len(tokens), np.nan); ok = np.zeros(len(tokens), bool)
    vals[H:] = g; ok[H:] = valid
    return vals, ok


def analyze():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from synthid import score_prefix
    tok = AutoTokenizer.from_pretrained("gpt2"); model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
    gens = {}
    for d in ("full", E5DIR, "e3_h", "e3_ctrl"):
        gens.update(R.load_gens(os.path.join(here, d)))
    hf = R.load_gens(out)
    pids = [tok.encode(x) for x in R.PROMPTS]
    rows = []
    # reference rows from our implementation (already computed in the matching e5 results.json)
    ours = {(r["policy"], r["H"]): r for r in json.load(open(os.path.join(here, E5DIR, "results.json")))["rows"] if r["policy"] != "plain"}
    ours_plain = [r for r in json.load(open(os.path.join(here, E5DIR, "results.json")))["rows"] if r["policy"] == "plain"][0]
    for v in VARIANTS:
        for H in HS:
            d4 = np.full((P, S), np.nan); lp = d4.copy(); z = {l: d4.copy() for l in (20, 100, 200)}; zp = {l: d4.copy() for l in (20, 100, 200)}; nn = d4.copy()
            for s in range(S):
                for p in range(P):
                    t = hf[jid(v, H, s, p)]
                    g4 = [tuple(t[i:i + 4]) for i in range(len(t) - 3)]
                    d4[p, s] = len(set(g4)) / len(g4); lp[p, s] = R.ppl_of(model, pids[p], t)
                    vals, ok = hf_scores(t, s, H, v)
                    for l in z:
                        z[l][p, s] = score_prefix(vals, ok, l, H, M)[1]
                    nn[p, s] = ok[H:].sum()
                    tp = hf[jid("hf_plain", 0, s, p)]
                    vals, ok = hf_scores(tp, s, H, v)
                    for l in zp:
                        zp[l][p, s] = score_prefix(vals, ok, l, H, M)[1]
            f = lambda a: [float(np.nanmean(a)), R.boot_ci(lambda i: np.nanmean(a[i]), P)]
            row = {"variant": v, "H": H, "n": int(d4.size), "distinct4": f(d4), "loop_rate": float((d4 < 0.5).mean()),
                   "geo_ppl": [float(np.exp(np.nanmean(lp))), [float(np.exp(c)) for c in R.boot_ci(lambda i: np.nanmean(lp[i]), P)]],
                   "scored_positions_200": f(nn), "tpr": {}, "fpr": {}, "auroc200": None}
            for l in z:
                k = int((z[l] > R.Z_THR).sum()); kf = int((zp[l] > R.Z_THR).sum())
                row["tpr"][l] = [k / z[l].size, R.wilson(k, z[l].size)]; row["fpr"][l] = [kf / zp[l].size, R.wilson(kf, zp[l].size)]
            row["auroc200"] = R.auroc(z[200].ravel(), zp[200].ravel())
            rows.append(row); print("done", v, H, flush=True)
    d4 = np.full((P, S), np.nan); lp = d4.copy()
    for s_ in range(S):
        for p_ in range(P):
            t = hf[jid("hf_plain", 0, s_, p_)]; g4 = [tuple(t[i:i + 4]) for i in range(len(t) - 3)]
            d4[p_, s_] = len(set(g4)) / len(g4); lp[p_, s_] = R.ppl_of(model, pids[p_], t)
    base = {"distinct4": [float(np.nanmean(d4)), R.boot_ci(lambda i: np.nanmean(d4[i]), P)], "loop_rate": float((d4 < 0.5).mean()),
            "geo_ppl": [float(np.exp(np.nanmean(lp))), [float(np.exp(c)) for c in R.boot_ci(lambda i: np.nanmean(lp[i]), P)]]}
    json.dump({"hf_plain_baseline": base, "rows": rows, "T": T, "L": L, "m": M, "n_per_row": P * S}, open(os.path.join(out, "results.json"), "w"), indent=1)
    c = lambda v_, d=3: f"{v_[0]:.{d}f} [{v_[1][0]:.{d}f}, {v_[1][1]:.{d}f}]"
    cb = lambda v_, d=3: f"{v_[0]:.{d}f} [{v_[1][0]:.{d}f}, {v_[1][1]:.{d}f}]"
    md = [f"# HF SynthID-Text vs our implementation (T={T}, {L} tokens, m={M}, n={P*S} texts per row; FPR/AUROC from HF-generated unwatermarked texts (same generate() path, no watermark config) scored with HF g-values)\n",
          "Our rows are copied from e5/results.json: `mask` ~ HF masked, `none` ~ HF unmasked (history size 1). The g-value generators differ (HF: 65536-entry sampling table; ours: splitmix64 hash), so z-scores are comparable only qualitatively.\n",
          "HF unwatermarked baseline (same generate() path): distinct-4 " + cb(base["distinct4"]) + f", loop rate {base['loop_rate']:.3f}, geo PPL " + cb(base["geo_ppl"], 2) + " (ours: " + f"{ours_plain['distinct4'][0]:.3f} / {ours_plain['loop_rate']:.3f} / {ours_plain['geo_ppl'][0]:.2f})\n",
          "| system | H | distinct-4 | loop rate | geo PPL | scored pos @200 | TPR@20 | TPR@100 | TPR@200 | FPR@20 | FPR@200 | AUROC@200 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['variant']} | {r['H']} | {c(r['distinct4'])} | {r['loop_rate']:.3f} | {c(r['geo_ppl'], 2)} | {c(r['scored_positions_200'], 0)} | {r['tpr'][20][0]:.2f} | {r['tpr'][100][0]:.2f} | {r['tpr'][200][0]:.2f} | {r['fpr'][20][0]:.3f} | {r['fpr'][200][0]:.3f} | {r['auroc200']:.3f} |")
        o = ours[("mask" if r["variant"] == "hf_masked" else "none", r["H"])]
        md.append(f"| ours ({'mask' if r['variant']=='hf_masked' else 'none'}) | {r['H']} | {c(o['distinct4'])} | {o['loop_rate']:.3f} | {c(o['geo_ppl'], 2)} | {c(o['scored_positions_200'], 0)} | - | {o['tpr']['100'][0]:.2f} | {o['tpr']['200'][0]:.2f} | - | {o['fpr']['200'][0]:.3f} | {o['auroc']['100'][0]:.3f}* |")
    md.append("\n*our AUROC column is at 100 tokens (from E5); TPR@20 not shown for our rows here (see e5/exploratory_short.md).")
    open(os.path.join(out, "results.md"), "w").write("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    if "--analyze" in sys.argv:
        analyze()
    else:
        i, N = (0, 1) if SMOKE else (int(x) for x in sys.argv[sys.argv.index("--shard") + 1].split("/"))
        gen(i, N)
        if SMOKE:
            analyze()

"""Per-token entropy of the SAMPLING distribution (logits/T, EOS suppressed, top-k=100, renormalised) at every generated position of the E7 texts
(teacher-forced: the distribution the text's own prefix induced). Qwen3-8B 4-bit via MLX. Run with e7_qwen/.venv. Writes entropy_qwen.json."""
import json, os
from e7_lib import *
import mlx.core as mx
OUT = os.path.join(HERE, "gens")
G = {}
for ln in open(os.path.join(OUT, "gens_0of1.jsonl")):
    r = json.loads(ln); G[r["id"]] = r
from mlx_lm import load
model, tok = load(os.path.join(HERE, "model")); eos = eos_ids(tok)
res = {}
for n, (i, r) in enumerate(G.items()):
    # prompt tokens: recompute from id (p index)
    p = int(__import__("re").search(r"\|p(\d+)\|L", i).group(1)); pid = tok.encode(R.PROMPTS[p]); new = r["tokens"]
    x = mx.array([pid + new]); lg = model(x)[0].astype(mx.float32)[len(pid) - 1:-1]
    a = np.array(lg).astype(np.float64) / T
    a[:, eos] = -np.inf
    idx = np.argpartition(a, -TOPK, axis=1)[:, -TOPK:]
    top = np.take_along_axis(a, idx, 1); top -= top.max(1, keepdims=True)
    pr = np.exp(top); pr /= pr.sum(1, keepdims=True)
    ent = -(pr * np.log(np.maximum(pr, 1e-300))).sum(1)
    res[i] = {"mean_entropy_nats": float(ent.mean()), "per_token": [round(float(e), 4) for e in ent]}
    if n % 60 == 0: print(n, i, round(res[i]["mean_entropy_nats"], 3), flush=True)
json.dump(res, open(os.path.join(HERE, "entropy_qwen.json"), "w"))
print("done", len(res))

"""Same quantity for the GPT-2 small unwatermarked T=0.7 texts of the first 10 prompts x 3 seeds (the cached 'full' generations): per-token entropy
of the sampling distribution, (a) top-100 renormalised (as for Qwen) and (b) full vocabulary. Run with ../.venv (torch). Writes entropy_gpt2.json."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); PARENT = os.path.dirname(HERE)
sys.path.insert(0, PARENT); os.environ.setdefault("HF_HOME", os.path.join(PARENT, "hf_cache"))
import numpy as np, torch
import run_experiments as R
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained("gpt2"); model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
G = R.load_gens(os.path.join(PARENT, "full")); T = 0.7; res = {}
for s in range(3):
    for p in range(10):
        t = G[R.job_id("plain", T, 0, 0, s, p, 200)]; pid = tok.encode(R.PROMPTS[p])
        with torch.inference_mode():
            lg = model(torch.tensor([pid + t])).logits[0].double()[len(pid) - 1:-1] / T
        a = lg.numpy(); a[:, 50256] = -np.inf
        def ent(x):
            x = x - x.max(1, keepdims=True); pr = np.exp(x); pr /= pr.sum(1, keepdims=True)
            return -(pr * np.log(np.maximum(pr, 1e-300))).sum(1)
        idx = np.argpartition(a, -100, axis=1)[:, -100:]; top = np.take_along_axis(a, idx, 1)
        res[f"s{s}|p{p}"] = {"top100": float(ent(top).mean()), "full": float(ent(a).mean())}
json.dump(res, open(os.path.join(HERE, "entropy_gpt2.json"), "w")); print("done", len(res))

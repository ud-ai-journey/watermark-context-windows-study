"""E7: Qwen3-8B (MLX, 4-bit) generation pipeline reusing the project's own watermark code (../synthid.py, ../run_experiments.py).
Per generated token: logits -> /T -> EOS ids suppressed -> top-k=100 (rest -inf) -> softmax float64 -> tournament watermark (closed form, N=2,
m=30, WMState policies none/mask, hash of last H tokens + key) -> sample.
Exact shortcut: tokens outside the top-k have probability 0 and the closed form maps 0 -> 0, so the 30-layer watermark is computed on the 100
surviving tokens only (g-values are per-token deterministic, see test_e7.py for the equivalence check against the full-vocabulary computation)."""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); PARENT = os.path.dirname(HERE)
os.environ.setdefault("HF_HOME", os.path.join(HERE, "hf_cache"))
sys.path.insert(0, PARENT)
import numpy as np
import run_experiments as R            # PROMPTS, key_for, wilson, auroc, boot_ci, Z_THR (numpy only)
from synthid import WMState, position_scores, score_prefix, g_values, watermark_probs

MODEL_ID = "mlx-community/Qwen3-8B-4bit"
T, TOPK, M, L = 0.7, 100, 30, 200


def load_model():
    from mlx_lm import load
    model, tok = load(MODEL_ID)
    return model, tok


def eos_ids(tok):
    ids = {tok.eos_token_id}
    for s in ("<|im_end|>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(s)
        if i is not None and i >= 0:
            ids.add(int(i))
    return sorted(int(i) for i in ids if i is not None)


def topk_probs(logits64, temperature, k, eos):
    """logits (V,) float64 -> (support indices (k,), probabilities (k,)) after /T, EOS suppression, top-k, float64 softmax."""
    lg = logits64 / temperature
    lg[eos] = -np.inf
    idx = np.argpartition(lg, -k)[-k:]
    idx = idx[np.argsort(-lg[idx], kind="stable")]       # sorted by logit (deterministic order)
    z = lg[idx] - lg[idx].max()
    p = np.exp(z); p /= p.sum()
    return idx.astype(np.int64), p


def generate_mlx(model, prompt_ids, n_new, rng, wm=True, key=0, H=4, policy="none", fresh_key_rng=None, temperature=T, topk=TOPK, m=M, eos=()):
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    cache = make_prompt_cache(model)
    seq = list(prompt_ids); new = []
    st = WMState(key, H, m, policy, prompt_ids)
    lg = model(mx.array([seq]), cache=cache)[:, -1, :]
    t_wm = 0.0
    for step in range(n_new):
        l64 = np.array(lg[0].astype(mx.float32)).astype(np.float64)
        idx, p = topk_probs(l64, temperature, topk, list(eos))
        if wm:
            t0 = time.perf_counter()
            p = st.probs(p, seq, step, idx, fresh_key_rng)
            t_wm += time.perf_counter() - t0
        c = np.cumsum(p)
        j = int(min(np.searchsorted(c, rng.random() * c[-1]), len(idx) - 1))
        tok = int(idx[j]); seq.append(tok); new.append(tok); st.observe(seq)
        lg = model(mx.array([[tok]]), cache=cache)[:, -1, :]
        mx.eval(lg)
    return new, t_wm


def ppl_mlx(model, prompt_ids, new_ids):
    """mean NLL of the new tokens under the model itself (T=1, full vocabulary, no top-k); biased (same model that generated)."""
    import mlx.core as mx
    x = mx.array([list(prompt_ids) + list(new_ids)])
    lg = model(x)[0].astype(mx.float32)
    lg = lg[len(prompt_ids) - 1:-1]
    lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    tgt = mx.array(list(new_ids))
    nll = -mx.take_along_axis(lp, tgt[:, None], axis=1)[:, 0]
    return float(mx.mean(nll).item())


def peak_gb():
    import mlx.core as mx
    f = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
    return f() / 1e9

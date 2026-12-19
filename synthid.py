"""Own implementation of tournament-sampling watermarking (N=2 competitors, closed form).

numpy only at import time; torch is imported lazily inside generate().
NOT Google's code. The hash is splitmix64-style and is NOT cryptographic.
"""
import math
import numpy as np

U = np.uint64
GAMMA = U(0x9E3779B97F4A7C15)
MUL1 = U(0xBF58476D1CE4E5B9)
MUL2 = U(0x94D049BB133111EB)
LAYER_MULT = U(0xD6E8FEB86659FD93)
TOKEN_MULT = U(0xA0761D6478BD642F)
MASK64 = (1 << 64) - 1


def splitmix64(x):
    """splitmix64 mixer on uint64 scalars/arrays (overflow wraps by design)."""
    x = np.asarray(x, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = x + GAMMA
        z = (z ^ (z >> U(30))) * MUL1
        z = (z ^ (z >> U(27))) * MUL2
        z = z ^ (z >> U(31))
    return z


def context_hash(key, ctx):
    """Hash secret key + ordered context tokens into one uint64."""
    h = splitmix64(U(int(key) & MASK64))
    for t in ctx:
        h = splitmix64(h ^ U(int(t) + 1))
    return h


def g_values(key, ctx, tokens, m):
    """g-values in {0,1}, shape (m, len(tokens)), for each layer and candidate token."""
    h = context_hash(key, ctx)
    tokens = np.asarray(tokens, dtype=np.int64)
    with np.errstate(over="ignore"):
        layer_seed = splitmix64(h ^ ((np.arange(m, dtype=np.uint64) + U(1)) * LAYER_MULT))[:, None]
        tok_part = ((tokens.astype(np.uint64) + U(1)) * TOKEN_MULT)[None, :]
    z = splitmix64(layer_seed ^ tok_part)
    return ((z >> U(63)) & U(1)).astype(np.uint8)


def watermark_probs(p, g):
    """Apply N=2 tournament layer by layer (closed form). p: (V,), g: (m,V)."""
    p = np.asarray(p, dtype=np.float64)
    for l in range(g.shape[0]):
        gl = g[l].astype(np.float64)
        e = float((p * gl).sum())
        p = p * (1.0 + gl - e)
    return p / p.sum()


# ---------------- detection (no language model) ----------------
def position_scores(tokens, key, H, m, mode="pair"):
    """Per-position mean-g over layers and a validity mask.
    mode "pair"  (default, used in all earlier experiments): skip a position if its (context, token) pair was seen.
    mode "ctx":    skip a position if its context was seen earlier (matches generation policy "mask").
    mode "counts": never skip; seed uses (key, occurrence count of the context) (matches generation policy "counts")."""
    n = len(tokens)
    vals = np.full(n, np.nan)
    valid = np.zeros(n, dtype=bool)
    seen = set()
    counts = {}
    for i in range(H, n):
        ctx = tuple(int(t) for t in tokens[i - H:i])
        k = key
        if mode == "pair":
            pair = (ctx, int(tokens[i]))
            if pair in seen:
                continue
            seen.add(pair)
        elif mode == "ctx":
            if ctx in seen:
                continue
            seen.add(ctx)
        elif mode == "counts":
            c = counts.get(ctx, 0)
            counts[ctx] = c + 1
            k = (int(key) + c * 0x9E3779B97F4A7C15) & MASK64
        else:
            raise ValueError(mode)
        vals[i] = g_values(k, ctx, [tokens[i]], m)[:, 0].mean()
        valid[i] = True
    return vals, valid


def score_prefix(vals, valid, L, H, m):
    """mean and z over positions H..L-1 (prefix of length L). Returns (mean, z, n)."""
    v = vals[H:L][valid[H:L]]
    n = len(v)
    if n == 0:
        return float("nan"), float("nan"), 0
    mean = float(v.mean())
    z = (mean - 0.5) / math.sqrt(0.25 / (m * n))
    return mean, z, n


def detect(tokens, key, H, m):
    vals, valid = position_scores(tokens, key, H, m)
    return score_prefix(vals, valid, len(tokens), H, m)


# ---------------- generation (needs torch + a HF causal LM for generate()) ----------------
class WMState:
    """Per-text watermark state implementing repeated-context policies (probability side; no torch needed).
    policy "none":   always watermark with the context-keyed g-values (original behaviour).
    policy "mask":   SynthID-style: the first time a (fully generated) context occurs it is watermarked; later
                     occurrences are sampled WITHOUT watermark. Detect with mode="ctx".
    policy "counts": seed also depends on how many times this context occurred before (fresh g-values each repeat).
                     Detect with mode="counts".
    policy "ngram":  forbid tokens that would repeat an earlier 4-gram (prompt included), then watermark as "none".
                     Detect with mode="pair".
    Contexts are only recorded from step >= H on (when the context consists of generated tokens only), which is
    exactly what the detector can see."""

    def __init__(self, key, H, m, policy="none", prompt=()):
        self.key, self.H, self.m, self.policy = key, H, m, policy
        self.seen, self.counts, self.ng = set(), {}, {}
        seq = list(prompt)
        for i in range(len(seq) - 3):
            self.ng.setdefault(tuple(seq[i:i + 3]), set()).add(seq[i + 3])

    def observe(self, seq):
        if len(seq) >= 4:
            self.ng.setdefault(tuple(seq[-4:-1]), set()).add(seq[-1])

    def probs(self, p, seq, step, vocab, fresh_key_rng=None):
        H = self.H
        if self.policy == "ngram":
            banned = self.ng.get(tuple(seq[-3:]))
            if banned:
                q = p.copy(); q[list(banned)] = 0.0
                if q.sum() > 0:
                    p = q / q.sum()
        ctx = tuple(seq[-H:]); k = self.key
        rec = step >= H
        if self.policy == "mask" and rec:
            if ctx in self.seen:
                return p
            self.seen.add(ctx)
        elif self.policy == "counts" and rec:
            c = self.counts.get(ctx, 0); self.counts[ctx] = c + 1
            k = (int(self.key) + c * 0x9E3779B97F4A7C15) & MASK64
        if fresh_key_rng is not None:
            k = int(fresh_key_rng.integers(0, 2 ** 62))
        return watermark_probs(p, g_values(k, ctx, vocab, self.m))


def generate(model, prompt_ids, n_new, temperature, rng, watermark=True,
             key=0, H=4, m=30, eos_id=50256, fresh_key_rng=None, policy="none"):
    """Sample n_new tokens with KV cache. EOS prob forced to 0. Returns list of new token ids.
    fresh_key_rng: CONTROL ONLY - new random key every step (text not detectable).
    policy: repeated-context policy, see WMState (default "none" = original behaviour)."""
    import torch
    assert len(prompt_ids) >= 1  # prompts shorter than H just hash fewer context tokens for the first steps (those positions are never scored)
    seq = list(prompt_ids)
    new = []
    st = WMState(key, H, m, policy, prompt_ids)
    with torch.inference_mode():
        out = model(torch.tensor([seq]), use_cache=True)
        past = out.past_key_values
        logits = out.logits[0, -1]
        V = logits.shape[0]
        vocab = np.arange(V)
        for step in range(n_new):
            lg = logits.double().numpy() / temperature
            lg[eos_id] = -np.inf
            lg = lg - lg.max()
            p = np.exp(lg)
            p /= p.sum()
            if watermark:
                p = st.probs(p, seq, step, vocab, fresh_key_rng)
            c = np.cumsum(p)
            tok = int(min(np.searchsorted(c, rng.random() * c[-1]), V - 1))
            seq.append(tok)
            new.append(tok)
            st.observe(seq)
            out = model(torch.tensor([[tok]]), past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = out.logits[0, -1]
    return new

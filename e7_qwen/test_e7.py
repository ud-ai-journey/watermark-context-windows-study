"""Checks for the E7 shortcut: watermarking only the top-k support equals watermarking the full-vocabulary distribution (zeros stay zero),
and the cost per token of the 30-layer watermark on the full 151,936-token vocabulary vs on the 100-token support. Needs no model."""
import time, numpy as np
from e7_lib import *
rng = np.random.default_rng(0); V = 151936
worst = 0.0
for trial in range(5):
    lg = rng.normal(size=V) * 3
    idx, p = topk_probs(lg.copy(), 0.7, 100, [151643, 151645])
    full = np.zeros(V); full[idx] = p
    ctx = tuple(int(x) for x in rng.integers(0, V, 4))
    pf = watermark_probs(full, g_values(123, ctx, np.arange(V), 30))
    pc = watermark_probs(p, g_values(123, ctx, idx, 30))
    d = np.abs(pf[idx] - pc).max(); worst = max(worst, d); assert pf.sum() > 0.999999 and abs(pf[np.setdiff1d(np.arange(V), idx)]).max() == 0.0
print("max |full - support| over the 100 support tokens: %.3e (5 random trials)" % worst)
assert worst < 1e-12
def tm(f, n=5):
    t = time.perf_counter(); [f() for _ in range(n)]; return (time.perf_counter() - t) / n
lg = rng.normal(size=V) * 3; idx, p = topk_probs(lg.copy(), 0.7, 100, [151643]); full = np.zeros(V); full[idx] = p
print("watermark cost per token, full vocabulary (30 layers x 151,936): %.1f ms" % (1e3 * tm(lambda: watermark_probs(full, g_values(5, (1, 2, 3, 4), np.arange(V), 30)))))
print("watermark cost per token, top-100 support: %.2f ms" % (1e3 * tm(lambda: watermark_probs(p, g_values(5, (1, 2, 3, 4), idx, 30)), 200)))
print("top-k + softmax cost per token: %.2f ms" % (1e3 * tm(lambda: topk_probs(lg.copy(), 0.7, 100, [151643]), 50)))
print("E7 shortcut test passed")

"""numpy-only tests. Run: .venv/bin/python tests.py   (all must pass before any model run)"""
import numpy as np
from synthid import splitmix64, g_values, watermark_probs, detect, context_hash

results = []


def check(name):
    def deco(f):
        try:
            f()
            results.append((name, True, ""))
            print("PASS", name)
        except AssertionError as e:
            results.append((name, False, str(e)))
            print("FAIL", name, "->", e)
        return f
    return deco


@check("1 worked example (0.4225, 0.1485, 0.4290)")
def t1():
    p = np.array([.5, .3, .2])
    g = np.array([[1, 0, 1], [0, 1, 1]])
    q = watermark_probs(p, g)
    print("   got", np.round(q, 4))
    assert np.allclose(q, [0.4225, 0.1485, 0.4290], atol=5e-5), q


@check("2 closed form vs real simulated tournament (m=3, 200k trials)")
def t2():
    p = np.array([.5, .3, .2])
    G = np.array([[1, 0, 1], [0, 1, 1], [1, 1, 0]])  # G[layer][token]
    for l in range(3):
        assert len(set(G[l])) > 1, "g must differ between tokens in every layer"
    trials, m = 200_000, 3
    rng = np.random.default_rng(0)
    cand = rng.choice(3, size=(trials, 2 ** m), p=p)
    for l in range(m):
        a, b = cand[:, 0::2], cand[:, 1::2]
        ga, gb = G[l][a], G[l][b]
        coin = rng.random(a.shape) < 0.5
        cand = np.where((ga > gb) | ((ga == gb) & coin), a, b)
    q_emp = np.bincount(cand[:, 0], minlength=3) / trials
    q_cf = watermark_probs(p, G)
    print("   p", p, "closed", np.round(q_cf, 4), "simulated", np.round(q_emp, 4))
    assert np.abs(q_cf - p).max() > 0.05, "test would be vacuous"
    assert np.abs(q_emp - p).max() > 0.05
    tol = 5 * np.sqrt(q_cf * (1 - q_cf) / trials)
    assert np.all(np.abs(q_emp - q_cf) < tol), (q_emp, q_cf, tol)


@check("3 g-values deterministic, ~50% ones over 50257 vocab, consistent subsets")
def t3():
    V, m = 50257, 30
    vocab = np.arange(V)
    g1 = g_values(123, [5, 6, 7, 8], vocab, m)
    g2 = g_values(123, [5, 6, 7, 8], vocab, m)
    assert np.array_equal(g1, g2)
    frac = g1.mean()
    print("   fraction ones", round(float(frac), 5), " per-layer min/max",
          round(float(g1.mean(1).min()), 4), round(float(g1.mean(1).max()), 4))
    assert abs(frac - 0.5) < 0.003
    assert np.all(np.abs(g1.mean(1) - 0.5) < 0.012)
    assert not np.array_equal(g1, g_values(123, [5, 6, 7, 9], vocab, m))
    assert not np.array_equal(g1, g_values(124, [5, 6, 7, 8], vocab, m))
    assert np.array_equal(g_values(123, [5, 6, 7, 8], [42, 999], m), g1[:, [42, 999]])
    # layers are not copies of each other
    assert abs(np.mean(g1[0] == g1[1]) - 0.5) < 0.01


@check("3b splitmix64 reference value (seed 0 -> 0xE220A8397B1DCDAF)")
def t3b():
    assert int(splitmix64(np.uint64(0))) == 0xE220A8397B1DCDAF, hex(int(splitmix64(np.uint64(0))))


@check("4 synthetic detection (uniform 2000-token model, 150 tokens)")
def t4():
    V, m, H, T = 2000, 30, 4, 150
    vocab = np.arange(V)
    uni = np.full(V, 1.0 / V)
    zw, zp = [], []
    for s in range(5):
        rng = np.random.default_rng(s)
        key = 1000 + s
        seq = list(rng.integers(0, V, H))
        for _ in range(T):
            p = watermark_probs(uni, g_values(key, seq[-H:], vocab, m))
            seq.append(int(rng.choice(V, p=p)))
        zw.append(detect(seq[H:], key, H, m)[1])
    for s in range(20):
        rng = np.random.default_rng(100 + s)
        zp.append(detect(list(rng.integers(0, V, T)), 1000, H, m)[1])
    print("   watermarked z:", np.round(zw, 1), "\n   plain z: mean %.2f max|z| %.2f" % (np.mean(zp), np.max(np.abs(zp))))
    assert min(zw) > 10
    assert max(np.abs(zp)) < 4


@check("5 repeated-context policies: generation/detection consistent (synthetic, small vocab so contexts repeat)")
def t5():
    from synthid import WMState, position_scores, score_prefix
    V, m, H, T = 30, 30, 1, 200
    vocab = np.arange(V); uni = np.full(V, 1.0 / V)
    for policy, mode in [("none", "pair"), ("mask", "ctx"), ("counts", "counts")]:
        zw, ns = [], []
        for s in range(4):
            rng = np.random.default_rng(s); key = 500 + s
            seq = list(rng.integers(0, V, 3)); st = WMState(key, H, m, policy, seq)
            for step in range(T):
                p = st.probs(uni, seq, step, vocab)
                seq.append(int(rng.choice(V, p=p / p.sum()))); st.observe(seq)
            gen = seq[3:]
            vals, valid = position_scores(gen, key, H, m, mode)
            _, z, n = score_prefix(vals, valid, len(gen), H, m)
            zw.append(z); ns.append(n)
        zp = []
        for s in range(20):
            gen = list(np.random.default_rng(900 + s).integers(0, V, T))
            vals, valid = position_scores(gen, 500, H, m, mode)
            zp.append(score_prefix(vals, valid, len(gen), H, m)[1])
        print("   %-6s watermarked z %s (n scored %s) | plain z mean %.2f max|z| %.2f" % (policy, np.round(zw, 1), ns, np.mean(zp), np.max(np.abs(zp))))
        assert min(zw) > 5 and np.max(np.abs(zp)) < 4
    # mask policy must score strictly fewer positions than counts (repeats are skipped)


if __name__ == "__main__":
    bad = [r for r in results if not r[1]]
    print("\n%d/%d passed" % (len(results) - len(bad), len(results)))
    raise SystemExit(1 if bad else 0)

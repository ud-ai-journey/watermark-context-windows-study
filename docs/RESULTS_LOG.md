# SynthID-Text-style watermark: small independent reproduction

Own implementation of tournament-sampling watermarking (after Dathathri, Kohli et al., "Scalable watermarking for
identifying large language model outputs", Nature 634, 818-823, 2024, DOI 10.1038/s41586-024-08025-4),
evaluated on GPT-2 small (`gpt2`) with torch + transformers + numpy. Written from the task description, **not** copied from
Google's code. This README states no numbers from the paper; compare with the paper yourself.

## Files
- `synthid.py` - hashing / g-values, closed-form tournament, detector, KV-cache generation.
- `tests.py` - numpy-only tests (run first, no model). `.venv/bin/python tests.py`
- `run_experiments.py` - E1-E4, E6-lite. Generations are cached (resumable) in `full/gens_*.jsonl`; outputs `full/results.json`, `full/results.md`.
- `smoke/` - 3-prompt, 1-seed trial run of the same code (only for timing/plumbing; not evidence). `logs/` - run logs.
- `human/` - put `.txt` files here, then `.venv/bin/python run_experiments.py --analyze --out full` to fill E6-lite.

## What is implemented
- Secret key + last H tokens -> splitmix64-style hash -> g in {0,1} for every vocab token and each of m layers.
- N=2 tournament in closed form, layer by layer over the full vocab: `p'(x) = p(x) (1 + g(x) - sum_y p(y) g(y))`; then sample.
  EOS probability is set to 0 (before the watermark) so every sample reaches full length. KV cache used. float64 probabilities.
- Detection (no LM): for every token after the first H, mean of its m g-values; z = (mean - 0.5)/sqrt(0.25/(m n)), n = scored positions;
  positions whose (context, token) pair was already seen are skipped.
- Experiment texts are generated with the context = last H tokens including prompt tokens; the detector only sees generated tokens, so the first H generated tokens are not scored.

## Simplifications / deviations from the paper
1. **Closed form instead of sampling 2^m candidates.** Equivalent in distribution for N=2 (checked by test 2 on m=3); not a speed/implementation claim about the paper's method.
2. **No top-k / top-p.** Pure temperature sampling over the full vocab.
3. **Own hash (splitmix64-style), not Google's PRNG.** Not cryptographic, no claim of unforgeability. The sign bit of the mixed value is the g-bit; uniformity was only checked empirically (test 3).
4. **Detection is the plain mean score only.** Not the weighted-mean or Bayesian detectors; I did not implement them since I have not verified their formulas.
5. **z-score uses a normal approximation** assuming the m*n g-values are independent Bernoulli(0.5) under no watermark. They are not exactly independent (repeated n-gram contexts partially masked, shared structure in text), so FPR can deviate from the nominal ~1%; E1/E6 report the empirical FPR.
6. **Perplexity is scored with the same GPT-2 that generated the text**, which favours low-temperature / high-likelihood text and is not an independent quality measure. No human or larger-LM evaluation.
7. **E4 is a token-level stand-in for paraphrase** (random vocab-token substitution, random deletion on token ids). It is not a real paraphrase attack and no re-tokenisation of text is done.
8. **E6-lite human text** is two public-domain Project Gutenberg books (Austen, *Pride and Prejudice*, ebook 1342; Doyle, *The Adventures of Sherlock Holmes*, ebook 1661), with the Gutenberg header/footer stripped, scored in non-overlapping 100-token chunks. This is 19th-century fiction, not modern web text, and chunks from one book are correlated, so it says little about false positives on modern human writing.
9. Only 50 short prompts, 3 seeds (config in `results.json`); one model; a small-scale sanity study, not a replication of the paper's scale.

## Statistics
Every table reports n. AUROC and mean-z intervals: 95% percentile bootstrap resampling prompts (texts from the same prompt are correlated). TPR/FPR: Wilson 95% intervals treating texts as independent, which is somewhat optimistic because of prompt clustering.
Unwatermarked texts are scored with the key of the seed they were sampled under (the key does not influence unwatermarked sampling).
E2 uses one-factor-at-a-time variation (H in {1,2,4} at m=30; m in {10,20,30} at H=4), not the full grid; the (4,30) cell is the first 100 tokens of the E1 T=1.0 texts, and unwatermarked texts for E2 are prefixes of the E1 T=1.0 ones, scored with each config's own H and m.
Seeds change both the key and the sampling randomness. No settings were tuned after seeing results.

## Environment
Python 3.9.6, torch 2.8.0, transformers 4.57.6, numpy 2.0.2, CPU only, macOS arm64.

## Results (see `full/results.md`, `full/results.json`; logs in `logs/`)
Full run: 50 prompts x 3 seeds, GPT-2 small, ~35 min CPU. All 5 tests in `tests.py` pass.

Observations (my reading; mechanisms below are hypotheses, not tested):
- At T=1.0 detection was perfect in this sample at every length tested (AUROC 1.000, TPR 1.000 at z>2.326, 150 texts each). At T=0.5 TPR plateaued around 0.88 and did not improve from 50 to 200 tokens, because low-entropy, repetitive text gives few scored positions (mean ~65 of 200 after masking repeated (context, token) pairs) and little entropy for the watermark to use.
- Empirical false-positive rates on unwatermarked GPT-2 text ranged 0.0-2.7% per cell (nominal ~1%; intervals mostly include 1%); unwatermarked z had mean ~0 and sd ~1.0. On the two Gutenberg books: 0.85% over 10401 scores (3467 chunks x 3 keys; not independent).
- **E3 is confounded.** Watermarked texts had *lower* perplexity than unwatermarked at T=0.5 and 0.7 (and no clear difference at T=1.0), which should not be read as better quality: a post-hoc check showed watermarked texts are markedly more repetitive (distinct 4-gram fraction, 200-token texts: T=0.5 0.32 vs 0.56; T=0.7 0.62 vs 0.89; T=1.0 0.96 vs 0.995), and repetition is cheap under GPT-2. A plausible cause is that with a fixed hash of the last H tokens, a repeated context gets the identical g-values and hence the identical bias, reinforcing loops; I did not test this (e.g. by varying H). This repetition effect is a property of this implementation (no top-k/p, H=4 hash, GPT-2 small at low T) and I do not know whether it is comparable to the paper's method.
- E4: detection survived 20% random substitution/deletion (TPR 0.987 / 1.000) and degraded at 30% (0.853 / 0.933). Substitution hurt more than deletion; untested explanation: a substituted token breaks both its own score and the next H contexts.
- E2 differences between configs are visible only in mean z (ceiling effect for AUROC/TPR, all 1.000); the (4,30) cell is a prefix of the E1 texts rather than separate generations.

Not done: real paraphrase/translation attacks, other models, top-k/top-p, weighted-mean or Bayesian detectors, quality evaluation beyond same-model perplexity, modern human text, comparison against numbers in the paper.

## E3 follow-up: repetition vs context window H (`e3_repetition.py`, `e3_h/results.md`)
T=0.7, 200 tokens, m=30, 150 texts per row (H=4 watermarked and plain texts reused from the main run). Smaller H gave more repetition and lower perplexity, in order: distinct 4-gram fraction plain 0.891, H=4 0.616, H=2 0.388, H=1 0.234; geo-mean PPL 6.50, 3.88, 2.44, 1.88. This is consistent with the hypothesis that a repeated hashed context gets identical g-values and hence identical bias, which reinforces loops. It does not prove it: I did not run a control that breaks the repeat-context determinism (e.g. a fresh random key every step), nor H>4. Only T=0.7 was tested. Low-perplexity watermarked text here should be read as degeneration, not quality.

## E3 control (`e3_control.py`, `e3_ctrl/results.md`)
Same setting (T=0.7, 200 tokens, m=30, 150 texts per row). Added H=8 and a control that runs the same tournament with H=4 but draws a fresh random key at every step (so repeated contexts do not get repeated g-values; the text is undetectable by construction, so no z is reported). Distinct 4-gram fraction / geo-mean PPL: plain 0.891 / 6.50; control 0.893 / 6.43; H=8 0.818 / 5.45; H=4 0.616 / 3.88; H=2 0.388 / 2.44; H=1 0.234 / 1.88. The control is indistinguishable from plain text, and repetition decreases monotonically as H grows. So in this setup the repetition is attributable to the repeatable (context -> g-values) bias, not to the per-step tournament reweighting itself. Caveats: one model, one temperature, one prompt set; the same property is what makes detection possible, so it may be inherent to context-hashed watermarks at small H, and I make no claim about the paper's method (e.g. whether it adds repeated-context masking or other mitigations at generation time). `generate()` has an optional `fresh_key_rng` argument used only for this control, and its prompt-length assertion was relaxed to >= 1 token for H=8 (earlier runs never hit the old check).

## E5 policy study and draft paper (local only; nothing uploaded)
`PREREG.md` (written before the run), `e5_policies.py`, `e5_short.py`, results in `e5/results.md` and `e5/exploratory_short.md`, draft in `paper/paper.md`. Headline: skip-on-repeat (`mask`) and occurrence-count seeding (`counts`) restore unwatermarked-level diversity at every H (distinct-4 0.88-0.90) with no measurable detection cost at >=20 tokens; 4-gram blocking removes loops but raises same-model perplexity. Detection at 50-200 tokens is saturated at T=0.7, so those columns cannot rank policies; short-prefix results are exploratory. `synthid.py` now has `WMState` policies and detector modes (`pair` default = all earlier results; backup of the earlier version in `synthid_v1_backup.py`, outputs verified identical).

## Hugging Face comparison (`hf_compare.py`, `hf_cmp/results.md`, paper section 4.5)
Same protocol with `transformers` 4.57.6 SynthIDTextWatermarkingConfig (ngram_len = H+1, 30 keys, top_k disabled). HF default masking behaves like our `mask` (distinct-4 0.88-0.91, loop rate 0.03-0.05); HF with history size 1 (near-no masking) loops like our `none` (loop rate 0.83/0.70/0.38/0.13 at H=1/2/4/8 vs ours 0.96/0.71/0.41/0.14). HF unwatermarked baseline matches ours (distinct-4 0.884 vs 0.891). Detection here is the plain mean of HF g-values, not HF's Bayesian detector; g-value generators differ, so z-scores are only qualitatively comparable.

## T=1.0 replication (`SYNTH_T=1.0`, `run_T1.sh`, `e5_T1.0/results.md`, `hf_cmp_T1.0/results.md`, paper section 4.6)
Same policy grid, plus unmasked `none` at H=1/2/8 (H=4 and the unwatermarked texts reused from `full/`), and the Hugging Face comparison, at T=1.0 (3,600 newly generated texts; logs `logs/e5_T1.0_*.log`, `logs/hf_T1.0_*.log`). Not pre-specified: run after the T=0.7 results. Unhandled loop rate is 0.79/0.22/0.03/0.007 at H=1/2/4/8 (T=0.7: 0.96/0.71/0.41/0.14), `mask`/`counts`/`ngram` keep distinct-4 at 0.994-1.000 (plain 0.995), `ngram` no longer raises perplexity, detection at 50+ tokens is 1.00 everywhere (saturated), FPR 0-2.7% (n=150). HF default masking and HF history-size-1 behave like our `mask` and `none`. Not repeated at T=1.0: the fresh-key control, short-prefix detection, human-text FPR.

T=1.0 follow-ups (`e3_control.py`, `e5_short.py` with `SYNTH_T=1.0`, `run_T1b.sh`; `e3_ctrl_T1.0/results.md`, `e5_T1.0/exploratory_short.md`; paper section 4.6): fresh-key control at H=4 gives distinct-4 0.996 (plain 0.995; unhandled H=4 watermark 0.956), run for H=4 only. Short prefixes: TPR 0.99-1.00 at 20 and 30 tokens for every policy x H; at 10 tokens 0.93-1.00 for H<=4 and 0.43-0.51 for H=8 (first H tokens unscored). Not pre-specified.

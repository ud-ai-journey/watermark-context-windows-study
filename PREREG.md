# Pre-specification (written BEFORE running the policy experiments; 2026-12-18; local file, no external timestamp)

Question: for a SynthID-style tournament watermark (GPT-2 small, T=0.7, 200 tokens, m=30, 50 prompts x 3 seeds),
(a) how does the context window H affect repetition and detection power, and
(b) do repeated-context policies remove the repetition, and at what detection cost?

Conditions: policy in {none (already run), mask (skip watermark on repeated context, SynthID-style), counts (seed includes
occurrence count of the context), ngram (forbid repeating 4-grams, then watermark)} x H in {1,2,4,8}; plus unwatermarked
text and the fresh-key control (already run). Detector matched to policy (none/ngram: pair-mask; mask: context-mask; counts: counts-seed).

Primary metrics (fixed now): distinct-4-gram fraction; loop rate = share of texts with distinct-4-gram fraction < 0.5;
TPR at z>2.326 at 50/100/200 tokens; FPR of unwatermarked texts under the SAME detector config; AUROC at 100 tokens;
geometric-mean GPT-2 perplexity (same-model, biased; secondary).

Predictions (may be wrong; all results will be reported either way):
P1 mask, counts, ngram raise distinct-4 at H=1,2 relative to none.
P2 mask reduces the number of scored positions, hence lowers TPR at short lengths for small H.
P3 counts keeps scored positions near the full length; whether it restores diversity is unknown to me.
P4 ngram restores diversity but may lower detectability or raise perplexity.
No settings will be changed after seeing results; extra experiments, if any, will be labelled exploratory.

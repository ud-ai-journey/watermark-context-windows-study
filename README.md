Independent reimplementation of tournament-sampling text watermarking, with experiments on repetition, detection and false positives. Not affiliated with or endorsed by Google DeepMind.

**Authors:** Boya Uday Kumar (Independent researcher, Hyderabad, India, hello@udayboya.com, udayboya.com) and Chilamkuri Srikanth Reddy

## What this repository is
Code, prompts, cached generations, result tables and run logs for a small controlled study of the N=2 tournament-sampling watermark used by SynthID-Text (Dathathri et al., Nature 634, 2024). It contains:
- `synthid.py`: a from-scratch implementation (closed-form tournament sampling, a non-cryptographic splitmix64-style hash, a plain-mean detector with a normal-approximation z-score, and several repeated-context policies: `none`, `mask`, `counts`, `ngram`, plus a fresh-key control).
- Experiments on GPT-2 small (T=0.7 and T=1.0), a comparison with the Hugging Face `transformers` SynthID-Text implementation, a false-positive check on two public-domain books, and one small-n experiment on Qwen3-8B (4-bit, MLX).

**It is not Google's code and was not compared with it.** Limitations: small models only, a plain-mean detector (no Bayesian detector), perplexity scored by the generating model, no paraphrase attacks, and 30 texts per cell in the Qwen experiment. The experiments were designed, run and written up by an AI system (Claude, Anthropic) working under Boya Uday Kumar's direction.

## Paper
Boya Uday Kumar and Chilamkuri Srikanth Reddy (2026). *Context Windows, Repetition and Detectability in Tournament-Sampling Watermarks: A Small Controlled Study.* Zenodo. https://doi.org/10.5281/zenodo.25777640

It is a preprint and has not been peer reviewed. Its text is licensed CC BY 4.0 (see `LICENSE-paper`); the PDF is on Zenodo, not in this repository.

## Licence
Code: MIT (see `LICENSE`).

## How to reproduce
Everything below was run with Python 3.9.6 on an Apple-silicon Mac (24 GB RAM).

**GPT-2 experiments and tests**
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # numpy 2.0.2, torch 2.8.0, transformers 4.57.6
python tests.py                        # 6 tests, numpy only
```
`transformers` 4.57.6 is required for the Hugging Face comparison (`hf_compare.py`): it uses `SynthIDTextWatermarkingConfig`, whose behaviour was inspected in that version. GPT-2 weights are downloaded automatically from the Hugging Face Hub on first use.

Re-analyse the cached generations (they are included, so no generation is needed):
```
python run_experiments.py --analyze            # E1-E4 / E6-lite tables (T=0.7); needs GPT-2 for perplexity
python e5_policies.py --analyze                # policy grid, T=0.7
SYNTH_T=1.0 python e5_policies.py --analyze    # same at T=1.0
python hf_compare.py --analyze                 # Hugging Face comparison (SYNTH_T=1.0 for T=1.0)
```
Generation scripts are resumable and cache to `gens_*.jsonl`; keys are derived deterministically (`key_for(seed)`). `run_T1.sh` and `run_T1b.sh` are the T=1.0 drivers (they `cd` to their own folder). The human-text false-positive check (`e6_policies.py`, `e6_ci.py`) needs two public-domain Project Gutenberg texts that are **not** included: Austen, *Pride and Prejudice* (ebook 1342) and Doyle, *The Adventures of Sherlock Holmes* (ebook 1661). Strip the Gutenberg header and footer and put them in `human/*.txt`.

**Qwen3-8B experiment (`e7_qwen/`, Apple silicon only, MLX)**
```
cd e7_qwen
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # mlx 0.29.3, mlx-lm 0.29.1 (pinned for Python 3.9)
bash dl_model.sh                       # downloads the model files (about 4.6 GB) into e7_qwen/model/
bash run_full.sh                       # about 44 minutes on the machine used
python e7_analyze.py                   # rebuild results.md from the cached generations (numpy only)
python entropy_analyze.py              # entropy vs detection (uses the cached entropy_*.json)
```
- **Model:** `mlx-community/Qwen3-8B-4bit`, revision `545dc4251c05440727734bcd94334791f6ab0192` (4-bit, group size 64). **The weights are not included; download them yourself.** `run_info.json` records the SHA-256 of the weights file and the exact environment.
- `e7_analyze.py` and `entropy_analyze.py` run from the included generations without the model. `entropy_qwen.py` and `entropy_gpt2.py` regenerate the entropy files and need the models.

## Folder map
| path | content |
|---|---|
| `synthid.py`, `tests.py` | implementation and its tests |
| `run_experiments.py` | prompts (50), keys, metrics, bootstrap; E1-E4 and E6-lite |
| `e3_repetition.py`, `e3_control.py` | repetition vs history size H; fresh-key control |
| `e5_policies.py`, `e5_short.py`, `e6_policies.py`, `e6_ci.py`, `PREREG.md` | policy grid, short-prefix detection, human-text false positives with chunk-cluster CIs, pre-specified predictions |
| `hf_compare.py` | Hugging Face implementation comparison |
| `e7_qwen/` | Qwen3-8B pipeline, results, entropy analysis, cached generations |
| `full/`, `e3_h/`, `e3_ctrl/`, `e3_ctrl_T1.0/`, `e5/`, `e5_T1.0/`, `hf_cmp/`, `hf_cmp_T1.0/` | results (`results.md`, `results.json`) and cached generations |
| `logs/` | run logs (local paths replaced by `<repo>` or `<home>`) |
| `docs/RESULTS_LOG.md` | the original README and run log of the first runs |

Contact: hello@udayboya.com

#!/bin/zsh
# T=1.0 replication: our policy grid (+ unmasked 'none' rows), then the Hugging Face comparison. Resumable.
cd "$(dirname "$0")"
export SYNTH_T=1.0 HF_HOME="$PWD/hf_cache"
PY=.venv/bin/python
mkdir -p logs
for i in 0 1 2 3; do $PY e5_policies.py --shard $i/4 > logs/e5_T1.0_$i.log 2>&1 & done; wait
$PY e5_policies.py --analyze > logs/e5_T1.0_analyze.log 2>&1
for i in 0 1 2 3; do $PY hf_compare.py --shard $i/4 > logs/hf_T1.0_$i.log 2>&1 & done; wait
$PY hf_compare.py --analyze > logs/hf_T1.0_analyze.log 2>&1
echo ALLDONE > logs/T1.0_done.flag

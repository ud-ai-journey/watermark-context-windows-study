#!/bin/zsh
cd "$(dirname "$0")"
export SYNTH_T=1.0 HF_HOME="$PWD/hf_cache"
PY=.venv/bin/python
$PY e5_short.py > logs/e5_short_T1.0.log 2>&1 &
for i in 0 1 2 3; do $PY e3_control.py --shard $i/4 > logs/e3ctrl_T1.0_$i.log 2>&1 & done; wait
$PY e3_control.py --analyze > logs/e3ctrl_T1.0_analyze.log 2>&1
echo DONE > logs/T1.0b_done.flag

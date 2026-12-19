#!/bin/zsh
cd "$(dirname "$0")"; mkdir -p logs
export HF_HOME="$PWD/hf_cache"
.venv/bin/python e7_run.py --run >> logs/full_run.log 2>&1
echo DONE > logs/full_done.flag

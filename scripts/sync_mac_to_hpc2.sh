#!/usr/bin/env bash
set -euo pipefail

mac_root="/Users/keke/coding/HPC/projects/quant_ai_etf_research"
hpc_target="kli800@hpc2login.hpc.hkust-gz.edu.cn:/hpc2hdd/home/kli800/projects/quant_ai_etf_research/"

cd "$mac_root"

rsync -avzR \
  --exclude ".git" \
  --exclude "__pycache__" \
  --exclude ".venv" \
  --exclude ".env" \
  --exclude ".ipynb_checkpoints" \
  --exclude ".DS_Store" \
  ./configs/ \
  ./src/ \
  ./data/raw/ \
  ./data/clean/ \
  ./data/features/ \
  ./data/labels/ \
  ./data/model/ \
  ./requirements.txt \
  ./environment.yml \
  "$hpc_target"

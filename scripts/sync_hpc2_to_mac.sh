#!/usr/bin/env bash
set -euo pipefail

mac_root="/Users/keke/coding/HPC/projects/quant_ai_etf_research"
hpc_root="kli800@hpc2login.hpc.hkust-gz.edu.cn:/hpc2hdd/home/kli800/projects/quant_ai_etf_research"

mkdir -p "$mac_root/models" "$mac_root/reports" "$mac_root/data/predictions" "$mac_root/data/backtest"

rsync -avz \
  --exclude ".git" \
  --exclude "__pycache__" \
  --exclude ".venv" \
  --exclude ".env" \
  --exclude ".ipynb_checkpoints" \
  --exclude ".DS_Store" \
  "$hpc_root/models/" "$mac_root/models/"

rsync -avz \
  --exclude ".git" \
  --exclude "__pycache__" \
  --exclude ".venv" \
  --exclude ".env" \
  --exclude ".ipynb_checkpoints" \
  --exclude ".DS_Store" \
  "$hpc_root/reports/" "$mac_root/reports/"

rsync -avz \
  --exclude ".git" \
  --exclude "__pycache__" \
  --exclude ".venv" \
  --exclude ".env" \
  --exclude ".ipynb_checkpoints" \
  --exclude ".DS_Store" \
  "$hpc_root/data/predictions/" "$mac_root/data/predictions/"

rsync -avz \
  --exclude ".git" \
  --exclude "__pycache__" \
  --exclude ".venv" \
  --exclude ".env" \
  --exclude ".ipynb_checkpoints" \
  --exclude ".DS_Store" \
  "$hpc_root/data/backtest/" "$mac_root/data/backtest/"

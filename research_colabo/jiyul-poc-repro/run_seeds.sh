#!/usr/bin/env bash
# 5-seed run of both conditions (spec A13). Per seed, jiyul and opro run concurrently; seeds run one after another.
# Requires the servers from serve/start_servers.sh.
cd "$(dirname "$0")/CriSPO"
mkdir -p ../logs
for seed in ${SEEDS:-42 43 44 45 46}; do
  for m in jiyul opro; do
    ../.venv/bin/python -W ignore -m experiments.jiyul.run --method $m --seed $seed > ../logs/seed${seed}_${m}.log 2>&1 &
  done
  wait
  echo "seed $seed done: $(ls data/experiments/jiyul/*_seed${seed}/summary.json 2>/dev/null | wc -l)/2 summaries"
done

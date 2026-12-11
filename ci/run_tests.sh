#!/usr/bin/env bash
# Local equivalent of the pinned test job.
set -euo pipefail

python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
python -m pytest -q

python experiments/reproduce_table1.py \
  --self-check --out /tmp/tc-self --aggregation pooled --quiet
python experiments/reproduce_table1.py \
  --self-check --out /tmp/tc-self-pt --aggregation per_trace_mean --quiet

echo "pinned suite and both synthetic modes passed"

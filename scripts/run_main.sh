#!/usr/bin/env bash
# Main run (150 questions; FC on a 60-question stratified slice), then ablations, judge and report.
# Each stage checks its own spend against an estimate and stops the chain if it overshoots 1.5x.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
CFG=configs/main.yaml

spend() { $PY -m memory.llm spend --config $CFG --plain; }

before=$(spend)
stage() {  # stage <name> <estimate_usd> <command...>; each stage's "after" is the next stage's "before"
  local name=$1 est=$2; shift 2
  echo "== $name (estimate \$$est), spend before \$$before"
  "$@"
  local after; after=$(spend)
  echo "== $name done: used \$$(awk -v a="$after" -v b="$before" 'BEGIN { printf "%.4f", a - b }'), total \$$after"
  if awk -v a="$after" -v b="$before" -v e="$est" 'BEGIN { exit !(a - b > 1.5 * e) }'; then
    echo "!! $name used more than 1.5x its estimate; stopping"; exit 3
  fi
  before=$after
}

stage ours 6.6 $PY -m eval.run --config $CFG --system ours
stage rag 0.15 $PY -m eval.run --config $CFG --system rag
stage mem0 6.5 $PY -m eval.run --config $CFG --system mem0
stage fc 5.3 $PY -m eval.run --config $CFG --system fc --per-type 10
for a in no_bm25 no_supersession no_validator turns_only; do
  stage "ablation $a" 0.15 $PY -m eval.run --config configs/ablations/$a.yaml --system ours
done
stage judge 1.2 $PY -m eval.judge --config $CFG
$PY -m eval.report --config $CFG
echo "== ALL DONE, total spend \$$(spend)"

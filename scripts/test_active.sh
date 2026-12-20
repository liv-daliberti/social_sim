#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
failed_suites=0
pytest_selection=()
if [[ "${SOCIAL_SIM_MODEL_FREE:-0}" == 1 ]]; then
  pytest_selection=(-m 'not model_artifacts')
  printf '%s\n' 'Model-free review: live model-artifact checks are deselected; run make model-check separately.'
fi

run_suite() {
  local label="$1"
  local directory="$2"
  shift 2
  printf '\n==> %s\n' "$label"
  if (
    cd "$REPO_ROOT/$directory"
    python -m pytest -q "${pytest_selection[@]}" "$@"
  ); then
    :
  else
    failed_suites=$((failed_suites + 1))
  fi
}

run_suite "Experiment 1 human-materials review" "." \
  exp1_prospective/stage3_materials_annotation/tests
run_suite "Experiment 1 clustered uncertainty" "." \
  exp1_prospective/agent/tests
run_suite "Experiment 1 context reversal" "." \
  exp1_prospective/context_reversal/tests
run_suite "Experiment 1 fresh context reversal" "." \
  exp1_prospective/context_reversal/fresh/tests
run_suite "Experiment 1 robustness" "." \
  exp1_prospective/context_reversal/robustness/tests
run_suite "Experiment 1 ladder" "." \
  exp1_prospective/context_reversal/ladder/tests
run_suite "Experiment 2 appendix probe and deployed viewer" \
  "exp2_simulated_worlds/biased_news" tests
run_suite "Experiment 2 final Coin City" "exp2_v2/biased_news" tests
run_suite "Experiment 3 Coin City transfer" \
  "exp3_training_transfer/coin_city_structural" tests
run_suite "Experiment 3 mechanistic transfer" "." \
  exp3_training_transfer/coin_city_structural/mechanistic_transfer/tests
run_suite "Experiment 3 structural OOD" \
  "exp3_training_transfer/mechanism_family" tests
run_suite "Five-seed extension" "." \
  exp3_training_transfer/five_seed_extension/tests
run_suite "Experiment 4 historical Polymarket" \
  "exp3_training_transfer/polymarket" tests
run_suite "Deployed Experiment 3 viewer" \
  "exp3_training_transfer/elections" tests
run_suite "Paper layout" "." paper/tests
run_suite "Repository boundaries" "." tests
run_suite "Release tooling" "." release/tests
run_suite "Fixed-history updating" "." exp3_training_transfer/polymarket/fixed_history/tests
run_suite "A6000 extension" "." exp3_training_transfer/polymarket/qwen3_32b_a6000_matched50_20261111
run_suite "72B short extension" "." exp3_training_transfer/polymarket/qwen25_72b_short25_20261109
run_suite "14B factual news pilot" "." exp3_training_transfer/polymarket/factual_news_pilot_14b_20261110
run_suite "72B extension" "." exp3_training_transfer/polymarket/qwen25_72b_extension_20261107
run_suite "32B extension" "." exp3_training_transfer/polymarket/qwen3_32b_extension_20261107
run_suite "Factual news pilot" "." exp3_training_transfer/polymarket/factual_news_pilot_20261110
run_suite "Shuffled control diagnostics" "." exp3_training_transfer/overnight_diagnostics_20260921/shuffled_control
run_suite "Evidence diagnostics" "." exp3_training_transfer/overnight_diagnostics_20260921/evidence_use
run_suite "Learnability diagnostics" "." exp3_training_transfer/overnight_diagnostics_20260921/learnability

if ((failed_suites > 0)); then
  printf '\n%s suite(s) failed.\n' "$failed_suites" >&2
  exit 1
fi

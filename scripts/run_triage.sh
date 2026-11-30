#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT_DIR}/src"

python3 -m fulfillment_delay_triage audit \
  --config "${ROOT_DIR}/config/default_policy.yaml" \
  "$@"

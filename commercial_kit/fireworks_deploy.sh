#!/usr/bin/env bash
# Dry-Run-by-Default Fireworks AI $0-Idle Serverless LoRA Deployment Script (AV-17)
#
# Hosting Economics (04_OPEN_SOURCE_TO_REVENUE.md):
#   - Fixed Monthly Idle Floor: $0.00 / mo (NO $248.20/mo always-on 24/7 GPU pods!)
#   - Variable Serverless 8B LoRA Rate: $0.20 / 1M input & output tokens
#   - Base Model: Qwen/Qwen3-8B (Apache 2.0)
#
# Safety Rules:
#   - DRY-RUN BY DEFAULT: makes ZERO paid API or network calls unless `--deploy` is passed.
#   - Verifies PROVENANCE.json (Apache-2.0, zero Gemini/OpenAI/Claude scraping) before proceeding.
#   - Reads FIREWORKS_API_KEY and FIREWORKS_ACCOUNT_ID strictly from environment (never hardcoded).
#
# Usage:
#   bash commercial_kit/fireworks_deploy.sh                     # Dry-run compliance & command preview
#   bash commercial_kit/fireworks_deploy.sh --deploy            # Execute live Fireworks upload (Phase B gated)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROVENANCE_FILE="${REPO_ROOT}/PROVENANCE.json"

DEPLOY_MODE="false"
ADAPTER_DIR="${ADAPTER_DIR:-./checkpoints/v2_great_20261224_171119_dpo/checkpoint-best}"
MODEL_SLUG="${MODEL_SLUG:-qwen3-8b-rsi-critic-v1}"
BASE_MODEL_FIREWORKS="${BASE_MODEL_FIREWORKS:-accounts/fireworks/models/qwen3-8b}"

for arg in "$@"; do
  case "${arg}" in
    --deploy)
      DEPLOY_MODE="true"
      ;;
    --dry-run)
      DEPLOY_MODE="false"
      ;;
    --help|-h)
      echo "Usage: bash commercial_kit/fireworks_deploy.sh [--dry-run | --deploy]"
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument '${arg}'. Expected --dry-run or --deploy." >&2
      exit 2
      ;;
  esac
done

echo "[1/4] Checking Apache-2.0 & anti-distillation compliance in PROVENANCE.json..."
if [[ ! -f "${PROVENANCE_FILE}" ]]; then
  echo "ERROR: Missing ${PROVENANCE_FILE}" >&2
  exit 1
fi

PYTHON_BIN="python3"
if [[ -x "/opt/homebrew/bin/python3" ]] && ! command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="/opt/homebrew/bin/python3"
elif ! "${PYTHON_BIN}" --version >/dev/null 2>&1 && [[ -x "/opt/homebrew/bin/python3" ]]; then
  PYTHON_BIN="/opt/homebrew/bin/python3"
fi

"${PYTHON_BIN}" - "${PROVENANCE_FILE}" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
assert data.get("repository_license") == "Apache-2.0", "License must be Apache-2.0"
att = data.get("attestation", {})
assert att.get("zero_gemini_openai_claude_scraping") is True, "Zero-scraping attestation failed"
assert att.get("commercial_license_clean") is True, "Commercial license clean check failed"
print("  PASS: PROVENANCE.json verified Apache-2.0 & zero proprietary scraping.")
PY

echo "[2/4] Checking firectl CLI availability..."
if command -v firectl >/dev/null 2>&1; then
  echo "  FOUND: $(command -v firectl)"
  HAS_FIRECTL="true"
else
  echo "  INFO: firectl not installed locally (install via https://docs.fireworks.ai/tools-sdks/firectl/firectl before --deploy)."
  HAS_FIRECTL="false"
fi

echo "[3/4] Planned Fireworks AI \$0-Idle Serverless 8B LoRA Commands:"
cat <<EOF
  # Step A: Upload Apache-2.0 LoRA adapter to Fireworks (\$0 idle floor, \$0.20/1M tokens)
  firectl create model "${MODEL_SLUG}" "${ADAPTER_DIR}" \\
    --base-model "${BASE_MODEL_FIREWORKS}" \\
    --account-id "\${FIREWORKS_ACCOUNT_ID}"

  # Step B: Load LoRA onto Fireworks serverless multi-LoRA tier (\$0/mo fixed floor)
  firectl load-lora "accounts/\${FIREWORKS_ACCOUNT_ID}/models/${MODEL_SLUG}"

  # Step C: Start commercial_kit/api_server.py pointing at Fireworks serverless
  export RSI_BACKEND="openai_compat"
  export RSI_UPSTREAM_URL="https://api.fireworks.ai/inference/v1"
  export RSI_UPSTREAM_API_KEY="\${FIREWORKS_API_KEY}"
  export RSI_MODEL_ID="accounts/\${FIREWORKS_ACCOUNT_ID}/models/${MODEL_SLUG}"
  export RSI_API_KEY="\${RSI_API_KEY}"
  python3 -m commercial_kit.api_server --host 0.0.0.0 --port 8080

  # Step D: Example curl against POST /v1/audit
  curl -sS -X POST "http://127.0.0.1:8080/v1/audit" \\
    -H "Content-Type: application/json" \\
    -H "X-API-Key: \${RSI_API_KEY}" \\
    -d '{"schema_version":"1.0","iter_id":"demo-0001","tech_patch":{...},"sandbox_result":{...}}'
EOF

if [[ "${DEPLOY_MODE}" != "true" ]]; then
  echo "[4/4] DRY-RUN COMPLETE: 0 network calls made, \$0.00 spent. Pass --deploy only after Phase B Pre-Spend approval."
  exit 0
fi

echo "[4/4] Executing live Fireworks deployment (--deploy explicitly requested)..."
if [[ "${HAS_FIRECTL}" != "true" ]]; then
  echo "ERROR: firectl is required for --deploy." >&2
  exit 1
fi
if [[ -z "${FIREWORKS_ACCOUNT_ID:-}" || -z "${FIREWORKS_API_KEY:-}" ]]; then
  echo "ERROR: Export FIREWORKS_ACCOUNT_ID and FIREWORKS_API_KEY before --deploy." >&2
  exit 1
fi
if [[ ! -d "${ADAPTER_DIR}" ]]; then
  echo "ERROR: Adapter directory not found: ${ADAPTER_DIR}" >&2
  exit 1
fi

firectl create model "${MODEL_SLUG}" "${ADAPTER_DIR}" \
  --base-model "${BASE_MODEL_FIREWORKS}" \
  --account-id "${FIREWORKS_ACCOUNT_ID}"
firectl load-lora "accounts/${FIREWORKS_ACCOUNT_ID}/models/${MODEL_SLUG}"
echo "DEPLOYED: accounts/${FIREWORKS_ACCOUNT_ID}/models/${MODEL_SLUG}"

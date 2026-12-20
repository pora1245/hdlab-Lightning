#!/usr/bin/env bash
# Synthetic evidence only. Never update reviewed acceptance fixtures here.
set -euo pipefail
if [[ $# != 1 ]]; then
    echo "Usage: $0 OUTPUT_DIRECTORY" >&2
    exit 2
fi
reference="$(cd "$(dirname "$0")/../reference" && pwd)"
for oracle in fitq10_oracle fp8_kv_oracle qwen_gdn_router_oracle glm_oracle_vectors; do
    python3 -B -E "$reference/$oracle.py" --emit "$1"
done

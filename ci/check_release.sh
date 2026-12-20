#!/usr/bin/env bash
# Run on the audited build host, against the worker that will be released.
# The caller supplies the independently recorded digest and reviewed limits.
set -euo pipefail
if (( $# < 6 )); then
    echo "usage: $0 WORKER SHA256 BUILD_DIR INVENTORY.json OCCUPANCY.json PTXAS_LOG..." >&2
    exit 2
fi
worker=$1
digest=$2
build=$3
inventory=$4
occupancy=$5
shift 5
ci=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/hdlab-release.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
check_digest() {
    local actual
    actual=$(sha256sum < "$worker")
    if [[ ! "$digest" =~ ^[0-9a-f]{64}$ || "${actual%% *}" != "$digest" ]]; then
        echo "release worker SHA-256 mismatch" >&2
        exit 1
    fi
}
check_digest
python3 "$ci/check_features_sync.py" --require-build-files
python3 "$ci/check_tier2_isolation.py" --build-dir "$build" --require-coverage
cuobjdump --dump-resource-usage "$worker" > "$work/resources"
cuobjdump --dump-sass "$worker" > "$work/sass"
logs=()
for log in "$@"; do
    logs+=("--log=$log")
done
python3 "$ci/check_spill_and_regs.py" --inventory "$inventory" --occupancy "$occupancy" \
    --resources "$work/resources" --sass "$work/sass" "${logs[@]}"
check_digest
echo "Release build evidence passed for $digest"

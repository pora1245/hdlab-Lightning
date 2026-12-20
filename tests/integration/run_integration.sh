#!/usr/bin/env bash
# Offline CPU suite only. Hardware release evidence is supplied separately.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
work=$(mktemp -d /tmp/hdlab-integration.XXXXXXXX)
trap 'rm -rf -- "$work"' EXIT
export TMPDIR="$work" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
unset PYTHONOPTIMIZE
checks=0
check() {
    echo "Running $*"
    "$@" || return $?
    checks=$((checks+1))
}
py=(python3 -B -Werror)
check "${py[@]}" ci/check_features_sync.py --require-build-files
check "${py[@]}" ci/check_features_sync.py --self-test
check "${py[@]}" ci/check_tier2_isolation.py --self-test
check "${py[@]}" ci/check_spill_and_regs.py --self-test
check bash -n ci/check_release.sh
check bash ci/test_native.sh
# Compile the entire host core with depfiles and preprocessed sources for the object lint.
for src in cuda/core/*.cpp; do
    target="$work/$(basename "$src" .cpp)"
    flags=(-std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -Iinclude -Icuda)
    g++ "${flags[@]}" -E "$src" -o "$target.ii"
    g++ "${flags[@]}" -MMD -MF "$target.o.d" -c "$src" -o "$target.o"
    test -s "$target.o.d" && test -s "$target.ii" && test -s "$target.o" || exit 1
done
check "${py[@]}" ci/check_tier2_isolation.py --build-dir "$work" --objects
check "${py[@]}" tools/p0_verify/p0_a_manifest_audit.py --self-test
check "${py[@]}" tools/p0_verify/p0_c_numerical_ref.py --self-test
check "${py[@]}" tests/pressure/test_host_budget_pressure.py
check "${py[@]}" tests/integration/test_p0_contracts.py
check "${py[@]}" tools/p0_bench/p0e_amperexceed_c1.py --dry-run > "$work/p0e.log"
echo "P0-E dry run passed"
check "${py[@]}" tools/p0_bench/p0g_run.py --dry-run
check "${py[@]}" tools/p0_bench/p0g_run.py --self-test
check "${py[@]}" tools/p0_bench/phase_c_ab_runner.py --self-test
check "${py[@]}" tools/p0_verify/p0_d_abi_isolation_audit.py --self-test
echo "Host integration passed ($checks checks, 0 skips, 0 failures)"

#!/usr/bin/env bash
set -euo pipefail
reference="$(cd "$(dirname "$0")" && pwd)"
source_dir="$reference/../vectors_src"
work="$(mktemp -d /tmp/w8-ref.XXXXXXXX)"
cleanup() {
    for file in "$work"/*; do
        if [[ -f "$file" ]]; then unlink "$file"; fi
    done
    rmdir "$work"
}
trap cleanup EXIT
cd "$work"
export TMPDIR="$work"
"$source_dir/generate.sh" "$work"
sha256sum --check "$source_dir/synthetic.sha256"
g++ -std=c++20 -O2 -Wall -Wextra -Werror "$reference/fitq10_ref.cpp" -o "$work/w8_test"
mv -fT ./w8_test /tmp/w8_test
/tmp/w8_test all.fitq all.bin
/tmp/w8_test stored_unit.fitq stored_unit.bin
/tmp/w8_test --reject ./*.invalid
echo 'Independent CPU reference tests PASS'

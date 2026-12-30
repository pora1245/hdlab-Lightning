#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(mktemp -d /tmp/hdlab-abi.XXXXXXXX)
trap 'rm -rf "$out"' EXIT
export TMPDIR="$out" CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$out/target}"
# SHA-256 of the three frozen v1 C blocks concatenated in order.
echo "53a0be2e7e5a4f1369b351beb30bf61899b72096f9c37a840e64d2ecc0e372d4  include/hdlab_backend_abi.h" | sha256sum --check
python3 tests/abi/generate.py --check
flags=(-Iinclude -Icuda/abi -Wall -Wextra -Werror -pedantic)
gcc -std=c11 "${flags[@]}" -Wpadded tests/abi/abi_c11_check.c -o "$out/c"
g++ -std=c++20 "${flags[@]}" -Wpadded tests/abi/abi_layout_check.cpp -o "$out/cpp"
"$out/c"
"$out/cpp"
g++ -std=c++20 "${flags[@]}" cuda/abi/abi_shim.cpp tests/abi/firewall.cpp -o "$out/firewall"
"$out/firewall"
g++ -std=c++20 "${flags[@]}" -DHDLAB_MOCK_DRIVER cuda/abi/abi_shim.cpp tests/abi/firewall.cpp \
    -o "$out/mock-firewall"
"$out/mock-firewall"
g++ -std=c++20 "${flags[@]}" -Icuda -fPIC -c cuda/abi/registry_compat.cpp -o "$out/compat.o"
ar rcs "$out/compat.a" "$out/compat.o"
g++ -std=c++20 "${flags[@]}" -pthread -fPIC -shared -Wl,-z,defs -DHDLAB_LINK_REGISTRY=1 \
    cuda/abi/abi_shim.cpp tests/abi/manifest_driver.cpp "$out/compat.a" -o "$out/libhdlab_backend.so"
g++ -std=c++20 "${flags[@]}" -pthread tests/abi/manifest.cpp -L"$out" -Wl,-rpath,"$out" \
    -lhdlab_backend -o "$out/manifest"
"$out/manifest" tests/models/dsv41_{fitq20_tp2,mxfp4_tp4}.json
sed -nE 's/^(StatusC|uint32_t) (hdlab_[a-z_]+)\(.*/\2/p' include/hdlab_backend_abi.h | sort > "$out/want"
nm -g --defined-only "$out/firewall" | awk '$3 ~ /^hdlab_/ {print $3}' | sort > "$out/got"
diff -u "$out/want" "$out/got"
nm -D --defined-only "$out/libhdlab_backend.so" | awk '$3 ~ /^hdlab_/ {print $3}' | sort > "$out/shared"
diff -u "$out/want" "$out/shared"
cargo test --offline --locked -p hdlab-sys

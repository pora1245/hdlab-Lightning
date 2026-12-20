# Backend ABI v1

The public header is the concatenation of the three C blocks in sections
3.1 through 3.3 of the engine specification. The parity script checks its
frozen digest, regenerates the padding-free LP64 layout in memory, checks
all field offsets, links the exception tests and verifies exported names.

`python3 tests/abi/generate.py` updates the checked-in Rust bindings and
native assertions from the header. The generator accepts the restricted v1
declaration grammar and uses rustfmt. The offline cache contains no bindgen
executable or crate. A declaration change requires coordinated version
review before changing the frozen digest.

The native build links the C++20 shim to
`hdlab::abi::create_driver_from_manifest(const ManifestSpec&)`. Probe
reads exactly `OpenC.manifest_bytes` (1 byte through 1 MiB) at offset zero
without moving or closing the caller's FD. Use a flat JSON object or
`key=value` pairs. Quote paths with spaces. Unknown or duplicate keys,
nested containers and wrong JSON types return code 1. Legacy pairs also
accept `0` and `1` for booleans. The Rust `ple_table` format (e.g. `int8row`)
is separate from the optional `ple_table_path` asset location.

The reader normalizes Rust's JSON router precision `"fp32"` to `"fp32_fma"`.
Before calling the factory, probe returns code 2 for hardware FP8, linear
state other than `fp32`, or router precision other than `fp32_fma`.
The factory receives the original bytes in `raw_manifest` and
must copy anything it needs after probe. The compatibility archive lets
older registries select by name and execution mode. The selected driver
still receives the complete `OpenC` and can reject an unsupported manifest.

The shim owns one driver per active generation and checks the group ID.
Concurrent submissions on the same group return busy. Shutdown retires the
driver, including when it throws. The parity test links a host registry
fixture to exercise the production dispatch path without CUDA.

An optional `hdlab::abi::install_driver` override takes precedence on the
submitting thread. Keep the supplied driver alive through shutdown and
clear the override with `install_driver(nullptr)`. The offline Cargo build defines
`HDLAB_MOCK_DRIVER` to supply the thread-local CPU fixture. A native
integration build can set `HDLAB_BACKEND_LIB_DIR` to link an existing
`libhdlab_backend` exporting the eleven v1 symbols. Leave that variable
unset for the CPU tests.

The mock exercises text and control steps, masks, slot and page leases,
bounded staging and checksum-checked memory transfers. It simulates
completion with a pending poll followed by a terminal poll. Draft, verify,
device buffers, COW copy operations, encoder and Tap execution require the
corresponding native implementation. Rust control tests cover logical COW,
rollback and scheduling independently.

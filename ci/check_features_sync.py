#!/usr/bin/env python3
"""Check the shared feature defaults without running Cargo, CMake or a GPU build."""

import argparse
from pathlib import Path
import re
import shlex
import sys
import tempfile

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 workbench
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        from pip._vendor import tomli as tomllib


ROOT = Path(__file__).resolve().parents[1]
CMAKE = {
    "model_qwen38_fn": "MODEL_QWEN38",
    "model_qwen4_35b": "MODEL_QWEN4_35B",
    "model_glm53_flash": "MODEL_GLM53",
    "model_deepseek_v41_flash": "MODEL_DEEPSEEK_V41",
    "model_gemma4": "MODEL_GEMMA4",
    "model_muse_glimmer15": "MODEL_MUSE_GLIMMER15",
    "quant_fitq10": "QUANT_FITQ10",
    "quant_fitq20": "QUANT_FITQ20",
    "quant_gguf_compat": "QUANT_GGUF",
    "capability_vision": "VISION",
    "capability_drafter": "DRAFTER",
}


def read(path):
    return tomllib.loads(path.read_text(encoding="utf-8"))


def compare(label, actual, expected):
    if not isinstance(actual, dict):
        raise ValueError(f"{label} must be a table")
    for key in sorted(actual.keys() | expected.keys()):
        if key not in expected:
            raise ValueError(f"{label} unexpected feature {key}")
        if key not in actual or actual[key] is not expected[key]:
            raise ValueError(f"{label} {key} expected {expected[key]}, got {actual.get(key)!r}")


def forbid(names):
    for name in names:
        if "anthropic" in name.lower():
            raise ValueError(f"forbidden Anthropic feature {name}")


def check_cargo_names(table):
    forbid(table)
    for key, deps in table.items():
        if not isinstance(deps, list) or not all(isinstance(dep, str) for dep in deps):
            raise ValueError(f"Cargo feature {key} must be a dependency list")
        forbid(deps)


def check_cargo(data, features):
    expected = {key.replace("_", "-"): value for key, value in features.items()}
    metadata = data.get("workspace", {}).get("metadata", {}).get("hdlab_features")
    if metadata is None and "features" not in data:
        raise ValueError("Cargo.toml missing workspace.metadata.hdlab_features or features")
    if metadata is not None:
        # A mirrored false policy marker is data, never a Cargo [features] entry.
        if metadata.get("anthropic_api") is False:
            metadata = {key: value for key, value in metadata.items() if key != "anthropic_api"}
        forbid(metadata)
        # Metadata may use manifest keys or Cargo feature names.
        compare("Cargo metadata", metadata, features if set(metadata) & CMAKE.keys() else expected)
    if "features" in data:
        table = data["features"]
        check_cargo_names(table)
        defaults = set(table.get("default", []))
        if defaults - expected.keys():
            raise ValueError(f"unknown Cargo default(s) {sorted(defaults - expected.keys())}")
        pending = list(defaults)
        while pending:
            for dep in table.get(pending.pop(), []):
                if dep in table and dep not in defaults:
                    defaults.add(dep)
                    pending.append(dep)
        compare("Cargo features", {k: k in defaults for k in table if k != "default"}, expected)


# Recognize literal declarations including multiline option help, quoted '#'
# and parentheses, without executing untrusted build code.
CM_COMMAND = re.compile(
    r'#\[(=*)\[.*?\]\1\]|#[^\n]*|"(?:\\.|[^"\\])*"'
    r'|\b(option|set)\s*\(((?:"(?:\\.|[^"\\])*"|#[^\n]*|[^"#)])*)\)', re.I | re.S
)


def check_cmake(text, features):
    options = {}
    for command in CM_COMMAND.finditer(text):
        if command[2] is None:
            continue
        args = shlex.split(command[3], comments=True)
        if not args:
            continue
        name = args[0]
        forbid([name])
        if name == "CMAKE_CUDA_ARCHITECTURES":
            if args[1:2] != ["80-real"] or (len(args) > 2 and args[2] != "CACHE"):
                raise ValueError("CMake architecture must be 80-real")
        if not name.upper().startswith("HDLAB_ENABLE_"):
            continue
        if command[2].lower() != "option" or name in options:
            raise ValueError(f"overridden or duplicate CMake option {name}")
        if len(args) != 3 or args[2].upper() not in ("ON", "OFF"):
            raise ValueError(f"{name} needs an explicit ON/OFF default")
        options[name] = args[2].upper() == "ON"
    compare("CMake", options, {"HDLAB_ENABLE_" + CMAKE[k]: v for k, v in features.items()})


def check(root, require_build_files=False):
    manifest = read(root / "features.toml")
    build = manifest.get("build", {})
    if build.get("cuda_arch") != "80-real" or build.get("rust_version") != "1.100.1":
        raise ValueError("build requires cuda_arch = 80-real and rust_version = 1.100.1")
    features = manifest["features"].copy()
    if features.pop("anthropic_api", None) is not False:
        raise ValueError("anthropic_api must be false")
    forbid(features)
    if features.keys() != CMAKE.keys() or any(type(v) is not bool for v in features.values()):
        raise ValueError("expected exactly the boolean build features matching CMAKE")
    toolchain = root / "rust-toolchain.toml"
    if toolchain.exists() or require_build_files:
        if read(toolchain)["toolchain"]["channel"] != build["rust_version"]:
            raise ValueError("Rust toolchain channel disagrees with features.toml")
    cargo = root / "Cargo.toml"
    cmake = root / "CMakeLists.txt"
    if cargo.exists() or require_build_files:
        check_cargo(read(cargo), features)
    for member in sorted(root.glob("crates/*/Cargo.toml")):
        check_cargo_names(read(member).get("features", {}))
    if cmake.exists() or require_build_files:
        check_cmake(cmake.read_text(encoding="utf-8"), features)


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        flags = {key: key in ("model_qwen38_fn", "model_qwen4_35b", "model_muse_glimmer15", "model_deepseek_v41_flash", "model_gemma4", "quant_fitq10", "quant_fitq20", "capability_vision",
                             "capability_drafter") for key in CMAKE}
        manifest = ('[build]\ncuda_arch = "80-real"\nrust_version = "1.100.1"\n'
                    '[features]\nanthropic_api = false\n')
        manifest += "".join(f"{key} = {str(value).lower()}\n" for key, value in flags.items())
        cargo = "[workspace.metadata.hdlab_features]\n" + "".join(
            f'{k.replace("_", "-")} = {str(flags[k]).lower()}\n' for k in CMAKE)
        defaults = [k.replace("_", "-") for k in CMAKE if flags[k]]
        package = f"[features]\ndefault = {defaults!r}\n" + "".join(
            k.replace("_", "-") + " = []\n" for k in CMAKE)
        cmake = '# option(HDLAB_ENABLE_UNUSED "unused" OFF)\nset(CMAKE_CUDA_ARCHITECTURES 80-real)\n'
        cmake += "".join(f'option(HDLAB_ENABLE_{v}\n "use (#1)" {"ON" if flags[k] else "OFF"})\n'
                         for k, v in CMAKE.items())
        baseline = {"features.toml": manifest, "Cargo.toml": cargo, "CMakeLists.txt": cmake,
                    "rust-toolchain.toml": '[toolchain]\nchannel = "1.100.1"\n'}
        for file, contents in baseline.items():
            (root / file).write_text(contents)
        check(root, True)
        (root / "Cargo.toml").write_text("[workspace.metadata.hdlab_features]\n" +
                                        manifest.split("[features]\n")[1])
        check(root, True)
        (root / "Cargo.toml").write_text(package)
        check(root, True)
        (root / "Cargo.toml").write_text(cargo)
        bad = [
            ("Cargo.toml", cargo.replace("true", "false", 1)),
            ("Cargo.toml", package.replace(repr(defaults), "[]")),
            ("Cargo.toml", package.replace("quant-fitq10 = []", 'quant-fitq10 = ["model-glm53-flash"]')),
            ("Cargo.toml", package + "Anthropic-api = []\n"),
            ("Cargo.toml", cargo + "anthropic_api = true\n"),
            ("CMakeLists.txt", cmake + cmake),
            ("CMakeLists.txt", cmake.replace(" ON)", " OFF)", 1)),
            ("CMakeLists.txt", cmake + 'option(HDLAB_ENABLE_ANTHROPIC "api" OFF)\n'),
            ("CMakeLists.txt", cmake.replace("80-real", "90-real")),
            ("features.toml", manifest.replace("80-real", "80")),
            ("features.toml", manifest.replace("anthropic_api = false", "anthropic_api = true")),
            ("rust-toolchain.toml", '[toolchain]\nchannel = "stable"\n'),
        ]
        for file, contents in bad:
            (root / file).write_text(contents)
            try:
                check(root)
            except ValueError:
                pass
            else:
                raise AssertionError(f"accepted drift in {file}: {contents}")
            (root / file).write_text(baseline[file])
        print(f"feature sync self-test passed (both Cargo forms, {len(bad)} rejections)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=ROOT)
    parser.add_argument("--require-build-files", action="store_true",
                        help="require both build systems and the toolchain pin for integration")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        check(args.root, args.require_build_files)
        print("feature manifest and available build defaults agree")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        sys.exit(f"feature sync failed: {error}")

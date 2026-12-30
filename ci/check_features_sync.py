#!/usr/bin/env python3
"""Check generated Cargo features and profile resolution without compiling."""
import argparse
import contextlib
import io
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def check(root, self_test):
    sys.path.insert(0, str(root / "tools"))
    import build
    import components

    catalog = build.FEATURES
    if len(set(catalog.values())) != len(catalog):
        raise ValueError("duplicate native component key")
    default = build.CATALOG["build"]["default_profile"]
    components.sync_cargo(catalog, build.resolve(default)[1], root, check=True)
    if "--cmake-defaults" not in (root / "cmake/Features.cmake").read_text():
        raise ValueError("CMake no longer uses the model cards")
    for card in sorted((root / "profiles").glob("*/*.toml")):
        profile = card.relative_to(root / "profiles").with_suffix("").as_posix()
        _, selected, switches = build.resolve(profile, cmake=True)
        if profile.startswith("public/"):
            if components.PUBLIC_DENY.search(card.read_text()):
                raise ValueError(f"internal entry in {profile}")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            build.cmake_defaults(profile)
        for key, value in catalog.items():
            expected = "ON" if key in selected else "OFF"
            if f"set(HDLAB_ENABLE_{value} {expected})" not in out.getvalue():
                raise ValueError(f"{profile} missing {key}")
        if not switches <= build.SWITCHES.keys():
            raise ValueError(f"unknown switches in {profile}")
    if self_test:
        with tempfile.TemporaryDirectory() as tmp, patch.object(build, "ROOT", Path(tmp)):
            template = (root / "profiles/public/muse_glimmer15.toml").read_text()
            for tier in ("public", "dev"):
                path = Path(tmp) / "profiles" / tier / "test.toml"
                path.parent.mkdir(parents=True)
                for binding in ("off", "dynamic", "fused", "invalid"):
                    path.write_text(template.replace('"dynamic"', f'"{binding}"'))
                    try:
                        _, enabled, _ = build.resolve(f"{tier}/test")
                    except ValueError as exc:
                        if binding in ("off", "dynamic"):
                            raise
                        if ("Stage 2" in str(exc)) != (tier == "dev" and binding == "fused"):
                            raise
                    else:
                        if binding not in ("off", "dynamic") or (
                                ("capability_drafter" in enabled) != (binding == "dynamic")):
                            raise ValueError(f"{tier}: unexpected binding {binding}")
            # Exercise discovery without importing code from development branches.
            name = "dev/glm53_flash"
            path = Path(tmp) / "profiles/dev/glm53_flash.toml"
            path.write_text((root / "profiles/dev/glm53_flash.toml").read_text())
            key = "model_glm53_flash"
            if key in build.resolve(name, cmake=True)[1]:
                raise ValueError("absent GLM53 was selected")
            native = Path(tmp) / build.CATALOG["requires"][key]
            native.parent.mkdir(parents=True)
            native.write_text("add_library(hdlab_glm53 INTERFACE)\n")
            if key not in build.resolve(name)[1]:
                raise ValueError("available GLM53 was not selected")
            native.write_text("target_link_libraries(hdlab_glm53 PRIVATE CUDA::cublasLt)\n")
            try:
                build.resolve(name)
            except ValueError as exc:
                if "prohibited cuBLAS" not in str(exc):
                    raise
            else:
                raise ValueError("unsafe optional component accepted")
        name, selected, switches = build.resolve("public/muse_glimmer15")
        with tempfile.TemporaryDirectory() as tmp:
            for leak in ("glm53", "Qwen", "Gemma", "DeepSeek", "HDLAB_DSV41_EXPERIMENTAL",
                         'drafter_binding = "fused"'):
                (Path(tmp) / "features.toml").write_text(leak)
                try:
                    components.audit_sources(Path(tmp), name, selected, switches)
                except ValueError as exc:
                    if "source leaks" not in str(exc):
                        raise
                else:
                    raise ValueError(f"public source leak accepted: {leak}")
    print("Profile, Cargo and CMake selections agree")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=ROOT)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--require-build-files", action="store_true")
    args = parser.parse_args()
    check(args.root.resolve(), args.self_test)

#!/usr/bin/env python3
"""Select a model card once for CMake, Cargo and source distribution."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import tomllib

ROOT = Path(__file__).resolve().parents[1]
CATALOG = tomllib.loads((ROOT / "features.toml").read_text(encoding="utf-8"))
FEATURES = CATALOG["features"]
SWITCHES = CATALOG.get("switches", {})


def resolve(profile, cmake=False, *, quant=None, vision=None, drafter=None):
    if "/" not in profile:
        profile = "dev/" + profile
    if not re.fullmatch(r"(dev|public)/[a-z0-9_]+", profile):
        raise ValueError(f"invalid profile {profile!r}")
    card = tomllib.loads((ROOT / f"profiles/{profile}.toml").read_text(encoding="utf-8"))
    if quant is not None:
        card["quant"]["enabled"] = [quant]
        # internal-begin
        if card["model"]["enabled"] == ["deepseek_v41_flash"]:
            if quant not in ("fitq20", "mxfp"):
                raise ValueError("expected fitq20 or mxfp")
            card["quant"]["enabled"] = [] if quant == "mxfp" else [quant]
            flags = card.setdefault("compile_defines", {})
            flags["HDLAB_DSV41_QUANT_FITQ20"] = quant == "fitq20"
            flags["HDLAB_DSV41_QUANT_MXFP"] = quant == "mxfp"
        elif card["model"]["enabled"] == ["muse_glimmer15"]:
            if quant not in ("fitq10", "fitq20"):
                raise ValueError("unsupported Glimmer quantization")
        elif card["model"]["enabled"] not in (["qwen38_fn"], ["qwen4_35b"]) or quant != "fitq10":
            raise ValueError("unsupported quantization override")
        # internal-end
    if vision is not None:
        card["capabilities"]["vision"] = vision
    if drafter is not None:
        card["capabilities"]["drafter_binding"] = drafter
        if drafter == "off":
            for key, dep in SWITCHES.items():
                if dep == "HDLAB_ENABLE_DRAFTER":
                    card.get("compile_defines", {}).pop(key, None)
    binding = card["capabilities"].get("drafter_binding", "off")
    # internal-begin
    if profile.startswith("dev/") and binding == "fused":
        raise ValueError("drafter_binding=fused is reserved for Stage 2 and not implemented")
    # internal-end
    if binding not in ("dynamic", "off"):
        raise ValueError("drafter_binding must be off or dynamic")
    for section, keys in (("model", {"enabled", "optional"}), ("quant", {"enabled"}),
                          ("capabilities", {"vision", "drafter_binding"})):
        if card[section].keys() - keys:
            raise ValueError(f"unknown key in [{section}]")
    if not card["model"]["enabled"] or not isinstance(card["capabilities"]["vision"], bool):
        raise ValueError("select a model and set vision to true or false")
    if not all(isinstance(v, bool) for v in card.get("compile_defines", {}).values()):
        raise ValueError("compile switches must be boolean")
    selected = {f"{section}_{value}" for section in ("model", "quant")
                for value in card[section]["enabled"]}
    optional = {"model_" + value for value in card["model"].get("optional", [])}
    if card["capabilities"]["vision"]:
        selected.add("capability_vision")
    defines = card.get("compile_defines", {})
    switches = {key for key, value in defines.items() if value}
    if binding == "dynamic":
        selected.add("capability_drafter")
        switches.update(k for k, dep in SWITCHES.items()
                        if dep == "HDLAB_ENABLE_DRAFTER" and CATALOG["owners"][k] in selected)
    unknown = ((selected | optional) - FEATURES.keys()) | (defines.keys() - SWITCHES.keys())
    if profile.startswith("public/") and (defines or optional or len(card["model"]["enabled"]) != 1):
        raise ValueError("public cards require one model without optional components or internal defines")
    if unknown or card.keys() - {"model", "quant", "capabilities", "compile_defines", "build"}:
        raise ValueError(f"unknown profile entries in {profile}: {unknown}")
    for flag in switches:
        if CATALOG["owners"][flag] not in selected:
            raise ValueError(f"{flag}: model not selected")
        if SWITCHES[flag] and SWITCHES[flag] not in {"HDLAB_ENABLE_" + FEATURES[k] for k in selected}:
            raise ValueError(f"{flag} requires {SWITCHES[flag]}")
    # internal-begin
    if card["model"]["enabled"] == ["gemma4"] and binding != "off":
        raise ValueError("Gemma4 has no drafter")
    if card["model"]["enabled"] == ["deepseek_v41_flash"] and card["capabilities"]["vision"]:
        raise ValueError("DeepSeek does not support vision")
    if not cmake and binding == "off" and selected & {"model_qwen38_fn", "model_qwen4_35b"}:
        raise ValueError("The shared Qwen driver requires DraftRing. Set drafter_binding to dynamic.")
    # internal-end
    for key in optional | selected:
        path = CATALOG.get("requires", {}).get(key)
        if path and not (ROOT / path).is_file():
            if key in selected and not cmake:
                raise ValueError(f"{profile}: unavailable component {key} ({path} missing)")
            selected.discard(key)
        # internal-begin
        elif path and requires_cublas(ROOT / path):
            if key in optional:
                print(f"{profile}: skipping optional {key} with prohibited cuBLAS linkage", file=sys.stderr)
            elif not cmake:
                raise ValueError(f"{profile}: {key} requests prohibited cuBLAS linkage in {path}")
        # internal-end
        elif key in optional:
            selected.add(key)
    # internal-begin
    if quant and profile in ("public/muse_glimmer15_fitq10", "public/muse_glimmer15_fitq20"):
        profile = "public/muse_glimmer15_" + quant
    # internal-end
    return profile, selected, switches


# internal-begin
def requires_cublas(path):
    # Reject an incoming component before configuring its library targets.
    cmake = re.sub(r"(?m)#.*$", "", path.read_text(encoding="utf-8"))
    return re.search(r"(?<!\w)(?:CUDA::|-l|lib)?cublas(?:Lt)?\b", cmake, re.I) is not None
# internal-end
def cmake_defaults(profile):
    name, selected, switches = resolve(profile, cmake=True)
    config = tomllib.loads((ROOT / f"profiles/{name}.toml").read_text(encoding="utf-8")).get("build", {})
    default_fmad = config.get("fast_fmad", name.startswith("public/"))
    print(f'set(HDLAB_FAST_FMAD_DEFAULT {"ON" if default_fmad else "OFF"})')
    print('set(HDLAB_COMPONENTS', *FEATURES.values(), ')')
    for key, flag in FEATURES.items():
        default = "ON" if key in selected else "OFF"
        print(f'if(NOT DEFINED HDLAB_ENABLE_{flag})\n  set(HDLAB_ENABLE_{flag} {default})\nendif()')
        required = CATALOG.get("requires", {}).get(key)
        if required and not (ROOT / required).is_file():
            print(f'set(HDLAB_ENABLE_{flag} OFF)')
        # internal-begin
        elif required and requires_cublas(ROOT / required):
            print(f'if(HDLAB_ENABLE_{flag})\n  message(FATAL_ERROR "Prohibited cuBLAS link in {required}")\nendif()')
        # internal-end
    for flag, dependency in SWITCHES.items():
        print(f'if(NOT DEFINED {flag})\n  set({flag} {"ON" if flag in switches else "OFF"})\nendif()')
        if dependency:
            print(f'if(NOT {dependency})\n  set({flag} OFF)\nendif()')
    # internal-begin
    public_single_fitq = name.startswith('public/') and len(selected & {'quant_fitq10', 'quant_fitq20'}) == 1
    moe_models = {'model_deepseek_v41_flash', 'model_qwen38_fn', 'model_qwen4_35b', 'model_glm53_flash'}
    derived = {
        'HDLAB_ENABLE_QUANT_FRACTIONAL_Q4': not public_single_fitq,
        'HDLAB_ENABLE_QUANT_FP8': not public_single_fitq,
        'HDLAB_ENABLE_FITQ20_MOE': ('quant_fitq20' in selected) and bool(selected & moe_models),
    }
    for flag, on in derived.items():
        print(f'if(NOT DEFINED {flag})\n  set({flag} {"ON" if on else "OFF"})\nendif()')
    # internal-end

def run(args, **kwargs):
    print("+", *args, flush=True)
    subprocess.run(args, cwd=ROOT, check=True, **kwargs)


def output(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True, errors="replace")


def build(name, selected, switches, jobs, source, arch, fmad):
    folder = ROOT / "build" / name
    folder.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    options = {f"HDLAB_ENABLE_{flag}": key in selected for key, flag in FEATURES.items()}
    options.update({flag: flag in switches for flag in SWITCHES})
    if source != ROOT:
        # An exported tree has its own reduced feature catalog.
        options = {}
    run(["cmake", "-S", source, "-B", folder, "-G", "Ninja",
         "-DCMAKE_BUILD_TYPE=Release", "-DHDLAB_WITH_CUDA=ON", "-DBUILD_TESTING=OFF",
         "-DCMAKE_CUDA_ARCHITECTURES=" + arch, "-DHDLAB_PROFILE=" + name,
         "-DHDLAB_FAST_FMAD=" + ("ON" if fmad else "OFF"),
         *(f"-D{k}={'ON' if v else 'OFF'}" for k, v in options.items())])
    # Keep ptxas evidence even for incremental builds.
    log = folder / "ptxas.log"
    with log.open("ab") as stream:
        try:
            run(["cmake", "--build", folder, "--target", "hdlab_backend", "-j", str(jobs)],
                stdout=stream, stderr=subprocess.STDOUT)
        except subprocess.CalledProcessError:
            print("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-50:]), file=sys.stderr)
            raise
    env = dict(os.environ, HDLAB_BACKEND_LIB_DIR=str(folder / "cuda"))
    args = ["cargo", "build", "--manifest-path", source / "Cargo.toml", "--locked", "--release", "--target-dir", folder / "rust",
            "-p", "hdlab-worker", "-p", "hdlab-serve", "--no-default-features",
            "--features", ",".join(sorted(k.replace("_", "-") for k in selected)), "-j", str(jobs)]
    run(args, env=env)
    if os.name == "nt":
        dll, server, _ = binaries(folder)
        shutil.copy2(dll, server.parent / dll.name)
    print(f"build_seconds={time.monotonic() - start:.2f}", flush=True)
    return folder


def binaries(folder):
    windows = os.name == "nt"
    yield folder / "cuda" / ("hdlab_backend.dll" if windows else "libhdlab_backend.so")
    for binary in ["hdlab-serve", "hdlab-worker"]:
        yield folder / "rust/release" / (binary + ".exe" if windows else binary)


def inspect_binary(path, forbidden):
    if os.name == "nt":
        data = path.read_bytes()
        if data[:2] != b"MZ":
            raise ValueError(f"invalid Windows executable: {path}")
        if path.suffix == ".dll":
            if (path.parent.parent / "rust/release" / path.name).read_bytes() != data:
                raise ValueError("backend DLL copy mismatch")
            device = output("cuobjdump", "--dump-resource-usage", path)
            kernels = device.count(" Function ")
            if not kernels:
                raise ValueError("missing device code")
            print(f"device_functions={kernels}")
            data += device.encode()
        elif path.name == "hdlab-worker.exe" and b"hdlab_backend.dll" not in data.lower():
            raise ValueError("worker missing backend import")
        if b"cublas" in data.lower() or b"cublas" in data[::2].lower() or b"cublas" in data[1::2].lower():
            raise ValueError(f"cuBLAS reference in {path}")
        literals = sorted({m.group() for m in forbidden.finditer(data.decode("latin1"))})
        print(f"{path.name} bytes={path.stat().st_size} cuBLAS=0 strings={literals}")
        return [], literals
    symbols = output("nm", "-aC", path)
    dynamic = output("readelf", "-Wd", path)
    sections = output("readelf", "-WS", path)
    strings = output("strings", "-a", path)
    if not symbols.strip():
        raise ValueError(f"missing symbol table in {path}")
    if re.search("cublas", symbols + dynamic + strings, re.I):
        raise ValueError(f"cuBLAS reference in {path}")
    fat = re.search(r"\.nv_fatbin\s+\S+\s+\w+\s+\w+\s+(\w+)", sections)
    size = int(fat[1], 16) if fat else 0
    if path.suffix == ".so" and not size:
        raise ValueError("missing device code")
    if path.name == "hdlab-worker" and "libhdlab_backend.so" not in dynamic:
        raise ValueError("worker was not linked against the native backend")
    if path.suffix == ".so" and CATALOG["build"]["default_profile"].startswith("public/"):
        drivers = set(re.findall(r"hdlab::(\w+)::(?:Driver::|make_driver\(|model_name\()", symbols))
        allowed = {k.removeprefix("model_").split("_")[-1] for k in FEATURES if k.startswith("model_")}
        if not drivers & allowed or drivers - allowed - {"models"}:
            raise ValueError(f"unexpected driver set {drivers}")
    leaks = sorted({m.group() for m in forbidden.finditer(symbols + dynamic)})
    literals = sorted({m.group() for m in forbidden.finditer(strings)})
    print(f"{path.name} bytes={path.stat().st_size} .nv_fatbin={size} cuBLAS=0 "
          f"symbols={leaks} strings={literals}", flush=True)
    return leaks, literals


def check_manifest(root):
    import hashlib
    manifest = json.loads((root / "sources.json").read_text(encoding="utf-8"))
    actual = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in root.rglob("*") if p.is_file() and p.relative_to(root).parts[0]
              not in ("build", "target", ".git", "sources.json") and "__pycache__" not in p.parts}
    if actual != manifest:
        raise ValueError("source manifest mismatch")
    print(f"source_files={len(actual) + 1} manifest=ok", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="")
    parser.add_argument("--jobs", type=int, default=min(os.cpu_count() or 1, 4))
    parser.add_argument("--quant")
    parser.add_argument("--vision", action=argparse.BooleanOptionalAction)
    parser.add_argument("--drafter", metavar="{off,dynamic}")
    parser.add_argument("--cuda-arch")
    parser.add_argument("--fast-fmad", action=argparse.BooleanOptionalAction)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--verify-sass-vs", type=Path, action="append", default=[])
    parser.add_argument("--cmake-defaults", action="store_true", help=argparse.SUPPRESS)
    # internal-begin
    parser.add_argument("--export-sources", type=Path)
    parser.add_argument("--audit-dir", type=Path)
    parser.add_argument("--sync-cargo", action="store_true")
    # internal-end
    args = parser.parse_args(argv)
    profile = args.profile or CATALOG["build"]["default_profile"]
    if args.cmake_defaults:
        cmake_defaults(profile)
        return
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    name, selected, switches = resolve(profile, quant=args.quant, vision=args.vision, drafter=args.drafter)
    if (ROOT / "sources.json").exists() and (name, selected, switches) != resolve(profile):
        parser.error("this source pack is fixed to its exported components")
    config = tomllib.loads((ROOT / f"profiles/{name}.toml").read_text(encoding="utf-8")).get("build", {})
    arch = args.cuda_arch or config.get("cuda_arch", CATALOG["build"]["cuda_arch"])
    fmad = args.fast_fmad if args.fast_fmad is not None else config.get("fast_fmad", name.startswith("public/"))
    if not isinstance(fmad, bool) or config.keys() - {"fast_fmad", "cuda_arch"}:
        parser.error("invalid build options")
    root = ROOT
    verify = args.verify or args.verify_sass_vs
    forbidden = re.compile(CATALOG["build"].get("excluded", r"(?!)"), re.I)
    source = ROOT
    # internal-begin
    import components
    if args.sync_cargo:
        components.sync_cargo(FEATURES, resolve("dev/all")[1])
        return
    forbidden = components.public_deny(selected) if name.startswith("public/") else components.forbidden(selected, switches)
    if args.export_sources:
        components.export(args.export_sources, name, selected, switches, FEATURES)
        return
    if args.audit_dir:
        root = args.audit_dir.resolve()
        if not (root / "sources.json").is_file():
            raise ValueError("missing source manifest")
        components.audit_sources(root, name, selected, switches)
        verify = True
    elif name != "dev/all":
        source = ROOT / "build" / name / "sources"
        if source.exists():
            if source.is_symlink() or not (source / "sources.json").is_file():
                raise ValueError(f"not a generated pack: {source}")
            check_manifest(source)
            if any((source / extra).exists() for extra in ("build", "target", ".git")):
                raise ValueError(f"refusing to replace nested build or repository in {source}")
            shutil.rmtree(source)
        components.export(source, name, selected, switches, FEATURES)
    # internal-end
    if (root / "sources.json").exists():
        check_manifest(root)
    folder = root / "build" / name
    if root == ROOT:
        folder = build(name, selected, switches, args.jobs, source, arch, fmad)
    if verify:
        commands = json.loads((folder / "compile_commands.json").read_text(encoding="utf-8"))
        compiled = [Path(entry["file"]) for entry in commands]
        if sum(p.name == "abi_shim.cpp" for p in compiled) != 1:
            raise ValueError("expected exactly one ABI shim")
        if any("cublas" in entry["command"].lower() for entry in commands):
            raise ValueError("prohibited cuBLAS compile flag")
        for unit in compiled:
            parts = unit.parts
            # Ignore directory names in the user's checkout path.
            if "cuda" in parts:
                parts = parts[len(parts) - 1 - parts[::-1].index("cuda"):]
            if "models" in parts:
                model = unit.parent.name
                if model != "models" and "model_" + model not in selected:
                    raise ValueError(f"unexpected model unit {unit}")
            if "quant" in parts and unit.parent.name.startswith("fitq") and "quant_" + unit.parent.name not in selected:
                raise ValueError(f"unexpected quantization unit {unit}")
            if "capabilities" in parts and "capability_" + unit.parent.name not in selected:
                raise ValueError(f"unexpected capability unit {unit}")
        print(f"translation_units={len(compiled)}")
        if "capability_vision" not in selected:
            graph = output("cargo", "tree", "--manifest-path", (source if root == ROOT else root) / "Cargo.toml",
                           "--locked", "-p", "hdlab-serve", "--no-default-features",
                           "--features", ",".join(sorted(k.replace("_", "-") for k in selected)))
            if re.search(r"\b(image|exr|tiff|gif|png|zune-jpeg|ravif|image-webp|qoi|fdeflate|weezl|zune-inflate|zune-core|lebe|bit_field) v\d", graph):
                raise ValueError("image codec in non-vision feature graph")
            print("image_codecs=0")
        results = [inspect_binary(p, forbidden) for p in binaries(folder)]
        if args.verify_sass_vs:
            from sass import compare
            compare(next(binaries(folder)), args.verify_sass_vs, folder / "ptxas.log")
        if any(s or (lit and name.startswith("public/")) for s, lit in results):
            raise ValueError("excluded components found in binaries")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))

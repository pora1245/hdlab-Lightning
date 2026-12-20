#!/usr/bin/env python3
"""Check Tier 2 sources and compiler evidence for Tier 4 dependencies."""

import argparse
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
TREES = ("cuda/core", "cuda/comm", "cuda/dma", "cuda/table_store", "include/hdlab")
FORBIDDEN = ("cuda/models", "cuda/capabilities")
UNITS = {".c", ".cc", ".cpp", ".cxx", ".cu"}
SOURCES = UNITS | {".h", ".hh", ".hpp", ".hxx", ".cuh", ".inc", ".inl", ".ipp", ".tpp"}
PREPROCESSED = {".i", ".ii"}
# Keep quoted text (including comment-like content inside literals).
LEX = re.compile(r'''"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|//[^\n]*|/\*.*?\*/''', re.S)
INCLUDE = re.compile(r'^\s*#\s*include(?:_next)?\s*([<"])([^>"]+)[>"]', re.M)
BOUNDARY = r"(?:^|_|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z]))"
# DSpark is a shared block drafter. Its MoE and routed variants are model-specific.
MODEL_PREFIX = r"qwen|glm|deep_*seek|ced|d_*spark_*(?:moe|routed)"
# Keep camelCase boundaries case-sensitive while matching model names in any case.
DENIED = re.compile(BOUNDARY + rf"(?i:{MODEL_PREFIX})")
REGISTRY = re.compile(r"model_?registry|register_?model(?:_|$)|hdlab_enable_model_", re.I)
HINT = re.compile(rf"{MODEL_PREFIX}|model", re.I)


def denied_token(text):
    if not HINT.search(text):
        return None
    for token in re.findall(r"[A-Za-z0-9_]+", text):
        if REGISTRY.search(token) or DENIED.search(token):
            return token
    return None


def check_tokens(path, text):
    for lineno, line in enumerate(text.splitlines(), 1):
        token = denied_token(line)
        if token:
            raise ValueError(f"{path}:{lineno}: forbidden Tier 2 token {token}")


def under(path, directories):
    return any(path.is_relative_to(directory) for directory in directories)


def check_sources(root, files, banned, includes):
    pending = list(files)
    seen = set()
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        if under(path, banned):
            raise ValueError(f"forbidden Tier 2 source {path}")
        text = path.read_text(encoding="utf-8").replace("\\\n", "")
        text = LEX.sub(lambda m: " " if m[0].startswith("/") else m[0], text)
        for match in INCLUDE.finditer(text):
            quote, name = match.groups()
            search = ([path.parent] if quote == '"' else []) + includes
            for base in search:
                target = (base / name).resolve()
                if under(target, banned):
                    raise ValueError(f"{path}: forbidden include {name} -> {target}")
                if target.is_file():
                    if target.is_relative_to(root) or under(target, includes):
                        pending.append(target)
                    break
        # The compiler concatenates adjacent string literals after preprocessing.
        check_tokens(path, re.sub(r'"\s*"', "", text))


def check_object(path, device):
    commands = [["nm", "-C", str(path)], ["strings", "-a", "-n", "3", str(path)]]
    if device:
        commands.append(["cuobjdump", "--dump-elf-symbols", str(path)])
    for cmd in commands:
        output = subprocess.check_output(cmd)
        if not output.strip():
            raise ValueError(f"{path}: no evidence from {cmd[0]}")
        if cmd[0] == "cuobjdump":
            output = subprocess.check_output(["c++filt"], input=output)
        check_tokens(f"{path} ({cmd[0]})", output.decode(errors="replace"))


def dependencies(dep, bases):
    # A compiler rule may wrap lines, escape spaces and have -MP phony rules.
    text = dep.read_text(encoding="utf-8").replace("\\\n", " ")
    for line in text.splitlines():
        if not line.strip():
            continue
        target, sep, deps = line.partition(":")
        if not sep or not target.strip():
            raise ValueError(f"invalid dependency rule in {dep}")
        paths = shlex.split(deps)
        if not paths:
            continue
        # Keep a consistent working directory even for missing prerequisites.
        base = next((b for b in bases if (b / paths[0]).is_file()), bases[0])
        yield [(base / name).resolve() for name in paths]


def check(root, *, build=None, includes=(), objects=False, device=False, strict=False):
    root = root.resolve(strict=True)
    trees = [(root / d).resolve() for d in TREES]
    banned = [(root / d).resolve() for d in FORBIDDEN]
    if not root.is_dir():
        raise ValueError(f"expected a directory: {root}")
    files = set()
    binaries = set()
    cuda_objects = set()
    for tree in trees:
        paths = [p for p in tree.rglob("*") if p.is_file()]
        sources = {p.resolve() for p in paths if p.suffix.lower() in SOURCES}
        if strict and not sources:
            raise ValueError(f"missing Tier 2 sources in {tree}")
        files.update(sources)
        for path in paths:
            if path.suffix in PREPROCESSED:
                check_tokens(path, path.read_text())
            elif path.suffix == ".o" and objects:
                binaries.add(path)
    check_sources(root, files, banned, [*includes, root, root / "include", root / "cuda"])
    units = {p for p in files if p.suffix.lower() in UNITS}
    covered = set()
    build = build.resolve(strict=True) if build else root
    # For out-of-tree CMake builds resolve relative prerequisites against the
    # compiler's working directory. Ignore other tiers' dependency rules.
    depfiles = set(build.rglob("*.d"))
    for tree in trees:
        depfiles.update(tree.rglob("*.d"))
    for dep in sorted(depfiles):
        if not dep.is_file():
            continue
        local = under(dep, trees)
        if not local and build == root and "target" in dep.relative_to(root).parts:
            continue
        for paths in dependencies(dep, [build, root, dep.parent]):
            if not local and not under(paths[0], trees) and units.isdisjoint(paths):
                continue
            for path in paths:
                if under(path, banned):
                    raise ValueError(f"{dep}: forbidden dependency {path}")
            # Release collection contract: foo.o.d (or foo.d), foo.ii, foo.o.
            stem = dep.with_suffix("")
            if stem.suffix == ".o":
                stem = stem.with_suffix("")
            obj = Path(str(stem) + ".o")
            pre = Path(str(stem) + ".ii")
            if strict:
                if paths[0] not in units or not all(p.is_file() for p in paths):
                    raise ValueError(f"{dep}: incomplete or stale dependency evidence")
                if not obj.is_file() or not pre.is_file() or not pre.stat().st_size:
                    raise ValueError(f"{dep}: missing object or preprocessed evidence")
                covered.add(paths[0])
                if paths[0].suffix.lower() == ".cu":
                    cuda_objects.add(obj)
            if pre.exists():
                check_tokens(pre, pre.read_text())
            if strict or (objects and obj.exists()):
                binaries.add(obj)
    if strict and (not units or covered != units):
        raise ValueError(f"incomplete .d coverage for {sorted(units - covered)}")
    for path in sorted(binaries):
        check_object(path, device or path in cuda_objects)
    return len(files), len(binaries)


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        unit = root / "cuda/core/entry.cu"
        bridge = root / "include/hdlab/bridge.h"
        helper = root / "helpers/nested.h"
        plugin = root / "cuda/models/foreign.h"
        for path in (unit, bridge, helper, plugin):
            path.parent.mkdir(parents=True, exist_ok=True)
        unit.write_text('#include <hdlab/bridge.h>\n')
        bridge.write_text('#include "helpers/nested.h"\n')
        plugin.touch()
        helper.write_text(
            "// Shared 5-layer parallel block drafter (dspark)\n"
            "int dspark, dspark_drafter, DSpark, runDSparkDrafter, use_D_SPARK;\n"
            "int balanced = 0; // qwen in a comment\n"
        )
        check(root)

        def reject(path, contents, reason):
            old = path.read_text() if path.exists() else None
            path.write_text(contents)
            try:
                check(root)
            except ValueError as exc:
                if reason not in str(exc):
                    raise
            else:
                raise AssertionError(f"accepted {contents!r}")
            finally:
                if old is None:
                    path.unlink()
                else:
                    path.write_text(old)

        for directory in FORBIDDEN:
            reject(unit, f'#include <{directory}/foreign.h>', "forbidden include")
            reject(helper, f'#include "../{directory}/foreign.h"', "forbidden include")
        reject(unit, "void qwen38_gate();", "qwen38_gate")
        reject(bridge, 'const char *name = "GLM53";', "GLM53")
        reject(bridge, 'const char *name = "qwe" /* join */ "n38fn";', "qwen38fn")
        for token in (
            "deepseek_dspark", "dspark_moe", "dspark_routed", "deepseek", "glm53", "ced",
            "isQwen", "runGLM53Gate", "useDeepSeek", "launchCED", "launch_deep_seek",
            "runDSparkMoE", "DSparkRouted", "use_D_SPARK_MOE", "model_registry",
            "HDLAB_ENABLE_MODEL_TEST",
        ):
            reject(unit, f"int {token};", token)
        dep = root / "entry.o.d"
        reject(dep, "entry.o: cuda/core/entry.cu \\\n cuda/capabilities/hook.h\n", "forbidden dependency")
        reject(unit.with_suffix(".d"), "entry.o: entry.cu ../models/missing.h\n", "forbidden dependency")
        (root / "alias.h").symlink_to(plugin)
        reject(helper, '#include "alias.h"', "forbidden include")
        print("Tier 2 self-test passed (shared DSpark, includes, symbols, literals, aliases, .d and symlink)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=ROOT)
    parser.add_argument("-I", dest="includes", action="append", type=Path, default=[])
    parser.add_argument("--build-dir", type=Path, help="dependency root and compiler working directory")
    parser.add_argument("--objects", action="store_true", help="also scan objects with nm and strings")
    parser.add_argument("--device-symbols", action="store_true", help="also scan device symbols with cuobjdump")
    parser.add_argument("--require-coverage", action="store_true", help="require .d, .ii and .o for every unit")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        counts = check(args.root, build=args.build_dir, includes=[p.resolve() for p in args.includes],
                       objects=args.objects or args.device_symbols, device=args.device_symbols,
                       strict=args.require_coverage)
        print("Tier 2 isolation passed (%d source files, %d objects)" % counts)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Tier 2 isolation failed: {error}")

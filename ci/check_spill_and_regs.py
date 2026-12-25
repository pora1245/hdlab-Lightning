#!/usr/bin/env python3
"""Cross-check sm_80/sm_86 ptxas logs, final cuobjdump inventory and measured occupancy.

Use arch:mangled_name JSON keys for dual builds, or bare names for a single arch. See docs/integration/PHASE_B_CHECKLIST.md
for the inventory and measurement formats. No CUDA runtime is required for parsing.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys


ENTRY = re.compile(r"Compiling entry function\s+['\"]([^'\"]+)['\"]\s+for\s+['\"]([^'\"]+)['\"]\s*$")
PROPERTIES = re.compile(r"Function properties for\s+(\S+)\s*$")
SPILLS = re.compile(r"(?<!\S)(\d+)\s+(?:bytes?|B)\s+spill\s+(stores|loads)\b", re.I)
USED = re.compile(r"\bUsed\s+(\d+)\s+registers?\b", re.I)
ARCH = re.compile(r"^\s*(?:arch\s*=|code for)\s*(\S+)")
RESOURCE = re.compile(r"^\s*Function\s+([^:\s]+)\s*:\s*(.*)$")
FUNCTION = re.compile(r"^\s*Function\s*:\s*(\S+)\s*$")
ADDRESS = re.compile(r"^\s*/\*[a-fA-F0-9]{4,}\*/")
FATBIN = re.compile(r"^\s*Fatbin elf code\s*:", re.I | re.M)
GLOBAL_INIT = ".nv.global.init"
I2OPI_BYTES = {"__cudart_i2opi_f": 24, "__cudart_i2opi_d": 144}


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key}")
        result[key] = value
    return result


def load_map(path):
    data = json.loads(path.read_text(), object_pairs_hook=unique)
    if not isinstance(data, dict) or not data:
        raise ValueError(f"{path}: expected a nonempty JSON object keyed by kernel name")
    return data


def put(table, name, value, source):
    if name in table:
        raise ValueError(f"duplicate {source} for {name}")
    table[name] = value


def _named_records(table, arches=None):
    if arches is None:
        arches = {arch for arch, _ in table}
    return {(name if len(arches) == 1 and arch in arches else f"{arch}:{name}"): value
            for (arch, name), value in table.items()}


def parse_ptxas(log):
    return _named_records(_parse_ptxas(log))


def parse_resource_usage(text):
    return _named_records(parse_dump(text, sass=False))


def _parse_ptxas(log):
    """Only accept complete, unambiguous records from a single build job."""
    records = {}
    name = None
    properties = False
    spills = {}
    for line in log.splitlines():
        if re.search(r"\b(?:ptxas|nvcc|nvlink)\s+(?:fatal|error)\b", line, re.I):
            raise ValueError(f"compiler error: {line}")
        if re.search(r"\bspill(?:ed)?\b", line, re.I):
            fields = SPILLS.findall(line)
            if not name or not properties or not fields or len(fields) != line.lower().count("spill"):
                raise ValueError(f"unattributed or malformed spill report: {line}")
            for size, kind in fields:
                if int(size):
                    raise ValueError(f"{name}: {size} B spill {kind}")
                put(spills, kind.lower(), 0, f"{name} spill field")
        entry = ENTRY.search(line)
        if entry:
            if name is not None or line.count("Compiling entry function") != 1:
                raise ValueError(f"incomplete ptxas record for {name}")
            name, arch = entry.groups()
            if arch not in {"sm_80", "sm_86", "sm_87", "sm_89", "sm_90", "sm_100", "sm_103", "sm_120", "sm_121"}:
                raise ValueError(f"{name}: unexpected architecture {arch}")
            properties = False
            spills = {}
        elif "Compiling entry function" in line:
            raise ValueError(f"malformed entry: {line}")
        elif "Function properties for" in line:
            match = PROPERTIES.search(line)
            if not name or properties or not match or match[1] != name:
                raise ValueError(f"ambiguous function properties: {line}")
            properties = True
        elif USED.search(line):
            registers = USED.findall(line)
            if not name or len(registers) != 1 or spills.keys() != {"stores", "loads"}:
                raise ValueError(f"incomplete or ambiguous ptxas evidence: {line}")
            put(records, (arch, name), int(registers[0]), "ptxas record")
            name = None
    if name is not None or not records:
        raise ValueError(f"incomplete ptxas log (pending entry {name})")
    return records


def parse_dump(text, *, sass):
    """Each function must have an architecture and exactly one complete body."""
    result = {}
    arch = name = None
    body = []
    label = "SASS" if sass else "resource usage"

    def finish():
        if name is None:
            return
        if sass:
            if not body:
                raise ValueError(f"empty SASS for {name}")
            # Compare instructions and operands, independent of listing
            # addresses, whitespace, and trailing machine encodings.
            value = hashlib.sha256("".join(body).encode()).hexdigest()
        else:
            if len(body) != 1:
                raise ValueError(f"{name}: expected one REG field, got {body}")
            value = int(body[0])
        put(result, (arch, name), value, label)

    for line in text.splitlines():
        if re.search(r"Fatbin ptx code", line, re.I):
            raise ValueError("unexpected PTX in a real-only build")
        header = ARCH.match(line)
        if header:
            finish()
            name = None
            arch = header[1]
            if arch not in {"sm_80", "sm_86", "sm_87", "sm_89", "sm_90", "sm_100", "sm_103", "sm_120", "sm_121"}:
                raise ValueError(f"{label}: unexpected architecture {arch}")
            continue
        match = (FUNCTION if sass else RESOURCE).match(line)
        if match:
            finish()
            if not arch:
                raise ValueError(f"{label}: missing architecture for {match[1]}")
            name = match[1]
            body = []
            line = "" if sass else match[2]
        elif re.match(r"\s*Function\b", line):
            raise ValueError(f"malformed {label} header: {line}")
        if sass and ADDRESS.match(line):
            instruction = " ".join(re.sub(r"/\*.*?\*/", "", line).split())
            if name is None or not instruction:
                raise ValueError(f"malformed or orphan instruction: {line}")
            body.append(instruction + "\n")
        if not sass and re.search(r"\bREG\s*:", line):
            fields = re.findall(r"\bREG\s*:\s*(\d+)(?=\s|$)", line)
            if name is None or len(fields) != len(re.findall(r"\bREG\s*:", line)):
                raise ValueError(f"malformed or orphan resource usage: {line}")
            body.extend(fields)
    finish()
    return result


def check_inventory(expected, observed, source):
    if expected.keys() != observed.keys():
        missing = sorted(expected.keys() - observed.keys())
        extra = sorted(observed.keys() - expected.keys())
        raise ValueError(f"{source}: missing {missing}, unexpected {extra}")


def libdevice_bytes(image):
    """Account for every byte of one cubin's initialized globals by section index."""
    if GLOBAL_INIT not in image:
        return 0

    # cuobjdump --dump-elf prints hexadecimal section headers. Only .symtab
    # has shndx, so a name in --dump-elf-symbols alone cannot justify GLOBAL.
    lines = iter(image.splitlines())
    section = None
    for line in lines:
        fields = line.split()
        if fields == ["index", "value", "size", "info", "other", "shndx", "name"]:
            break
        if len(fields) == 10 and fields[-1] == GLOBAL_INIT:
            if section is not None or fields[5] != "PROGBITS":
                raise ValueError(f"unexpected global section: {line}")
            section, size = int(fields[0], 16), int(fields[2], 16)
    else:
        raise ValueError(f"missing ELF symbol table for {GLOBAL_INIT}")
    if not section:
        raise ValueError(f"missing {GLOBAL_INIT} section header")

    objects = {}
    for line in lines:
        fields = line.split(maxsplit=6)
        if not fields:
            continue
        if fields[0].startswith("."):
            break
        if len(fields) == 6:
            fields.append("")  # unnamed symbol
        if len(fields) != 7:
            raise ValueError(f"malformed ELF symbol: {line}")
        _, value, length, info, _, shndx, name = fields
        if int(shndx, 16) != section:
            continue
        kind = int(info, 16) & 0xf
        if kind == 3 and name == GLOBAL_INIT and int(length, 0) == 0:  # STT_SECTION
            continue
        if kind != 1 or I2OPI_BYTES.get(name) != int(length, 0):  # STT_OBJECT
            raise ValueError(f"unexpected {GLOBAL_INIT} symbol: {line}")
        put(objects, name, int(value, 0), GLOBAL_INIT)

    total = 0
    for name, offset in sorted(objects.items(), key=lambda item: item[1]):
        if offset != total:
            raise ValueError(f"{GLOBAL_INIT}: gap or overlap at {name}")
        total += I2OPI_BYTES[name]
    if not total or total != size:
        raise ValueError(f"{GLOBAL_INIT}: {size} bytes, accounted for {total}")
    return total


def check_device_globals(images, elf, symbols):
    for dump in (elf, symbols):
        if re.search(r"\.bss\b|\.nv\.global(?!\.init(?=\s|\(|$))", dump):
            raise ValueError("unexpected device scratch globals")

    usage = []
    for image in images:
        fields = re.findall(r"\bGLOBAL\s*:\s*(\S*)", image)
        if len(fields) > 1 or (fields and not fields[0].isdecimal()):
            raise ValueError(f"malformed or duplicate GLOBAL usage: {fields}")
        usage.append(int(fields[0]) if fields else 0)
    if GLOBAL_INIT not in elf:
        if any(usage) or GLOBAL_INIT in symbols:
            raise ValueError("unaccounted device globals")
        return

    # Both dumps follow fatbin order. Do not balance excess bytes in one
    # image against a missing constant in another.
    expected = [libdevice_bytes(image) for image in FATBIN.split(elf) if image.strip()]
    if usage != expected:
        raise ValueError(f"GLOBAL bytes per image: reported {usage}, expected {expected}")


def verify_build(logs, resources, elf, symbols, host_symbols):
    """Offline compile/link check. Release verification still needs measured occupancy."""
    # Separate cubins may instantiate the same header-defined kernel. Account
    # for every instance and its register count, including duplicate names.
    compiled, linked = Counter(), Counter()
    for log in logs:
        if re.search(r"\b[1-9]\d*\s+(?:bytes?|B)\s+stack frame\b", log, re.I):
            raise ValueError("nonzero ptxas stack frame")
        if re.search(r"entry function|Function properties|\bspill(?:ed)?\b|"
                     r"Used\s+\d+\s+registers?|\b(?:ptxas|nvcc|nvlink)\s+(?:fatal|error)\b", log, re.I):
            compiled.update(_parse_ptxas(log).items())
    if re.search(r"\b(?:STACK|LOCAL)\s*:\s*[1-9]", resources):
        raise ValueError("nonzero linked stack or local storage")
    images = [image for image in FATBIN.split(resources) if image.strip()]
    for image in images:
        linked.update(parse_dump(image, sass=False).items())
    if not compiled:
        raise ValueError("no ptxas kernel records")
    if compiled != linked:
        raise ValueError(f"kernel/register mismatch: compiled {compiled - linked}, linked {linked - compiled}")
    if not elf.strip() or not host_symbols.strip():
        raise ValueError("missing device ELF or host symbol evidence")
    for (_, name), regs in compiled:
        if not 1 <= regs <= 255:
            raise ValueError(f"{name}: invalid register count {regs}")
        if name not in symbols:
            raise ValueError(f"{name}: missing device symbol")
    check_device_globals(images, elf, symbols)
    # Scan both sides of the shared object. Inlined device helpers may still
    # expose their vector types through a host-side codec entry point.
    codec = re.search(r"e4m3fn|e4m3_?(?:code|value|encode|decode)|fp8vector|"
                      r"(?:kv|qsa|mla).*(?:e4m3|fp8)|(?:e4m3|fp8).*(?:kv|qsa|mla)",
                      symbols + "\n" + host_symbols, re.I)
    if codec:
        raise ValueError(f"unexpected software E4M3FN KV symbol: {codec[0]}")
    return sum(compiled.values())


def verify(expected, logs, resources, occupancy, sass):
    if not expected:
        raise ValueError("empty enabled-kernel inventory")
    compiled = {}
    for log in logs:
        for name, regs in _parse_ptxas(log).items():
            put(compiled, name, regs, "ptxas record")
    linked = parse_dump(resources, sass=False)
    hashes = parse_dump(sass, sass=True)
    arches = {arch for arch, _ in compiled}
    compiled, linked, hashes = (_named_records(table, arches) for table in (compiled, linked, hashes))
    for label, table in (("ptxas", compiled), ("cuobjdump", linked),
                         ("occupancy", occupancy), ("SASS", hashes)):
        check_inventory(expected, table, label)
    for name, limits in expected.items():
        if not isinstance(limits, dict) or limits.keys() - {"max_regs", "min_occupancy", "sass_sha256"}:
            raise ValueError(f"{name}: invalid kernel limits")
        ceiling, floor = limits.get("max_regs"), limits.get("min_occupancy")
        measured = occupancy[name]
        if type(ceiling) is not int or not 1 <= ceiling <= 255:
            raise ValueError(f"{name}: missing or invalid register ceiling")
        if any(type(v) not in (int, float) or not 0 < v <= 1 for v in (floor, measured)):
            raise ValueError(f"{name}: invalid occupancy fraction or floor")
        if not 0 < compiled[name] == linked[name] <= ceiling:
            raise ValueError(f"{name}: registers ptxas={compiled[name]} linked={linked[name]} max={ceiling}")
        if measured < floor:
            raise ValueError(f"{name}: occupancy {measured} below {floor}")
        if "sass_sha256" in limits and limits["sass_sha256"] != hashes[name]:
            raise ValueError(f"{name}: SASS differs from reviewed instruction hash")
    return hashes


def self_test():
    log = """ptxas info    : Compiling entry function 'tile' for 'sm_80'
ptxas info    : Function properties for tile
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 32 registers, used 0 barriers, 360 bytes cmem[0]
"""
    resources = """Fatbin elf code:
arch = sm_80
Resource usage:
 Common:
    GLOBAL:0
 Function tile:
    REG:32 STACK:0 SHARED:0 LOCAL:0
"""
    sass = """arch = sm_80
    Function : tile
       /*0000*/    MOV R1, R2 ;    /* 0x0000000000000000 */
       /*0010*/    EXIT ;          /* 0x1234 */
"""
    expected = {"tile": {"max_regs": 32, "min_occupancy": 0.5,
                         "sass_sha256": hashlib.sha256(b"MOV R1, R2 ;\nEXIT ;\n").hexdigest()}}
    good = dict(expected=expected, logs=[log], resources=resources, occupancy={"tile": 0.5}, sass=sass)
    verify(**good)
    build = dict(logs=[log], resources=resources, elf=".text.tile", symbols="STT_FUNC tile",
                 host_symbols="T hdlab_backend_probe")
    assert verify_build(**build) == 1
    assert verify_build(**{**build, "logs": [log, log], "resources": resources * 2}) == 2
    dual_logs = [log, log.replace("sm_80", "sm_86")]
    dual_resources = resources + resources.replace("sm_80", "sm_86")
    assert verify_build(**{**build, "logs": dual_logs, "resources": dual_resources}) == 2
    keys = ["sm_80:tile", "sm_86:tile"]
    assert parse_ptxas(log) == parse_resource_usage(resources) == {"tile": 32}
    assert parse_ptxas("".join(dual_logs)) == parse_resource_usage(dual_resources) == dict.fromkeys(keys, 32)
    verify(dict.fromkeys(keys, expected["tile"]), dual_logs, dual_resources,
           dict.fromkeys(keys, 0.5), sass + sass.replace("sm_80", "sm_86"))
    trig = resources.replace("GLOBAL:0", "GLOBAL:24")
    elf = """Fatbin elf code:
arch = sm_80
Sections:
Index Offset Size ES Align Type Flags Link Info Name
  0xb 0x400 0x80 0 0x80 PROGBITS 6 3 0 .text.tile
  0xc 0x480 0x18 0 4 PROGBITS 3 0 0 .nv.global.init
.section .symtab
 index value size info other shndx name
  0 0 0 0 0 0 (null)
  1 0 0 0x3 0 0xc .nv.global.init
  2 0 0x18 0x1 0 0xc __cudart_i2opi_f
  3 0 0x80 0x12 0x10 0xb tile
"""
    symbols = "STT_FUNC tile\nSTT_OBJECT STB_LOCAL STV_DEFAULT __cudart_i2opi_f\n"
    const = dict(resources=trig, elf=elf, symbols=symbols)
    assert verify_build(**{**build, **const}) == 1
    pair = dict(logs=[log, log], resources=trig * 2, elf=elf * 2, symbols=symbols * 2)
    assert verify_build(**{**build, **pair}) == 2
    other = elf.replace(GLOBAL_INIT, ".nv.constant3").replace("__cudart_i2opi_f", "lookup")
    mixed = dict(logs=[log, log], resources=resources + trig, elf=other + elf,
                 symbols=symbols.replace("__cudart_i2opi_f", "lookup") + symbols)
    assert verify_build(**{**build, **mixed}) == 2
    both = dict(resources=trig.replace("GLOBAL:24", "GLOBAL:168"),
                elf=elf.replace("0x480 0x18", "0x480 0xa8") + "  4 24 144 1 0 c __cudart_i2opi_d\n",
                symbols=symbols + "STT_OBJECT STB_LOCAL STV_DEFAULT __cudart_i2opi_d\n")
    assert verify_build(**{**build, **both}) == 1
    build_failures = [
        dict(resources=resources.replace("LOCAL:0", "LOCAL:4")),
        dict(logs=dual_logs, resources=resources * 2),
        dict(logs=[]), dict(logs=[log.replace("0 bytes spill loads", "8 bytes spill loads")]),
        dict(logs=[log.replace("0 bytes stack frame", "8 bytes stack frame")]),
        dict(resources=resources.replace("STACK:0", "STACK:8")),
        dict(resources=resources.replace("REG:32", "REG:33")), dict(elf=""), dict(symbols=""),
        dict(elf=".bss.scratch"), dict(elf=".nv.global"), dict(symbols="tile kv_e4m3"),
        dict(host_symbols="T decode_value(Fp8Vector)"), dict(host_symbols="T from_e4m3fn"),
        dict(resources=trig), dict(elf=elf, symbols=symbols),
        {**const, "elf": elf + ".bss.scratch\n"},
        {**const, "symbols": symbols + ".nv.global scratch\n"},
        {**const, "elf": elf.replace(GLOBAL_INIT, ".nv.global")},
        {**const, "elf": elf.replace(GLOBAL_INIT, ".nv.global.init.scratch")},
        {**const, "elf": elf.replace("__cudart_i2opi_f", "__cudart_other")},
        {**const, "elf": elf.replace("__cudart_i2opi_f", "__cudart_i2opi_f_extra")},
        {**const, "elf": elf + "  4 0 0 1 0 c scratch\n"},
        {**const, "elf": elf.split(".section .symtab")[0]},
        {**const, "elf": elf.replace("0xc __cudart", "0xb __cudart")},
        {**const, "elf": elf.replace("0x18 0x1", "0x10 0x1")},
        {**const, "elf": elf.replace("0x480 0x18", "0x480 0x20")},
        {**const, "resources": trig.replace("GLOBAL:24", "GLOBAL:32")},
        {**const, "resources": trig.replace("GLOBAL:24", "GLOBAL:24.0")},
        {**const, "resources": trig + "GLOBAL:24\n"},
        {**pair, "resources": resources + trig.replace("GLOBAL:24", "GLOBAL:48")},
        {**both, "elf": both["elf"].replace("24 144", "0 144")},
    ]
    for change in build_failures:
        try:
            verify_build(**{**build, **change})
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid build evidence: {change}")
    verify(**{**good, "sass": sass.replace("0010", "00a0").replace("1234", "FFFF")})
    verify({**expected, "tail": expected["tile"]}, [log, log.replace("tile", "tail")],
           resources + resources.replace("tile", "tail"), {"tile": 1, "tail": 0.7},
           sass + sass.replace("tile", "tail"))
    failures = [
        dict(logs=[log.replace("0 bytes spill stores", "4 bytes spill stores")]),
        dict(logs=[log.replace("0 bytes spill loads", "16 B spill loads")]),
        dict(logs=[log.replace("0 bytes spill loads", "1.0 bytes spill loads")]),
        dict(logs=[log.replace("0 bytes spill stores", "1,000 bytes spill stores")]),
        dict(logs=[log.replace(", 0 bytes spill loads", "")]),
        dict(logs=[log + "4 bytes spill loads\n"]),
        dict(logs=[log.replace("0 bytes spill stores", "0 bytes spill loads")]),
        dict(logs=[]), dict(logs=[""]), dict(logs=[log, log]), dict(logs=[log + log]),
        dict(logs=[log.replace("tile", "other")]),
        dict(logs=[log.replace("sm_80", "sm_90")]),
        dict(logs=[log.replace("Function properties for tile", "Function properties for other")]),
        dict(logs=[log + "nvcc fatal : build interrupted"]),
        dict(logs=[log.replace("32", "33")], resources=resources.replace("32", "33")),
        dict(logs=[log.replace("32", "31")]),
        dict(resources=""), dict(resources=resources + resources),
        dict(resources=resources.replace("REG:32", "REG:33")),
        dict(resources=resources.replace("REG:32", "")),
        dict(resources=resources.replace("REG:32", "REG:32 REG:?")),
        dict(resources=resources + "\nFatbin ptx code:\n"),
        dict(resources=resources.replace("sm_80", "sm_86")),
        dict(expected={}), dict(expected={"tile": {"max_regs": 32}}),
        dict(occupancy={}), dict(occupancy={"tile": 0.49}), dict(occupancy={"tile": float("nan")}),
        dict(sass=""), dict(sass=sass + sass), dict(sass=sass.replace("R1", "R3")),
        dict(sass=sass.replace("tile", "other")), dict(sass=sass.split("/*")[0]),
        dict(sass=sass.replace("sm_80", "sm_90")),
    ]
    for change in failures:
        try:
            verify(**{**good, **change})
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid evidence: {change}")
    print(f"kernel gate self-test passed (11 positive cases, {len(build_failures) + len(failures)} rejections)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--build-only", action="store_true", help="offline spill, register and symbol checks")
    parser.add_argument("--elf", type=Path, help="cuobjdump --dump-elf output")
    parser.add_argument("--symbols", type=Path, help="cuobjdump --dump-elf-symbols output")
    parser.add_argument("--host-symbols", type=Path, help="demangled nm output")
    parser.add_argument("--inventory", type=Path, help="reviewed JSON limits keyed by mangled entry")
    parser.add_argument("--log", "--ptxas", action="append", type=Path, help="one verbose log per job, repeatable")
    parser.add_argument("--resources", "--cuobjdump", type=Path, help="cuobjdump --dump-resource-usage output")
    parser.add_argument("--occupancy", type=Path, help="JSON minimum measured fraction per entry")
    parser.add_argument("--sass", type=Path, help="cuobjdump --dump-sass output")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.build_only:
        if not all((args.log, args.resources, args.elf, args.symbols, args.host_symbols)):
            parser.error("build-only requires --log, --resources, --elf, --symbols and --host-symbols")
        if args.inventory or args.occupancy or args.sass:
            parser.error("use release verification for inventory, occupancy and SASS")
        count = verify_build((file.read_text() for file in args.log), args.resources.read_text(),
                             args.elf.read_text(), args.symbols.read_text(), args.host_symbols.read_text())
        print(f"{count} entries, matching registers, zero spills, "
              "no device scratch globals or E4M3FN KV symbols")
        return
    if not all((args.inventory, args.log, args.resources, args.occupancy, args.sass)):
        parser.error("require --inventory, --log, --resources, --occupancy and --sass")
    hashes = verify(load_map(args.inventory), (file.read_text() for file in args.log),
                    args.resources.read_text(), load_map(args.occupancy), args.sass.read_text())
    print(json.dumps(hashes, sort_keys=True, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(f"kernel gate failed: {error}")

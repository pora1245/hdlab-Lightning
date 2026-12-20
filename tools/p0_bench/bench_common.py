"""Shared benchmark receipt checks."""
from pathlib import Path
import re
import subprocess

from p0_common import integer, loads, require, sha


def tokenizer(path):
    # Load exactly the deployed tokenizer, locally. No templating or BOS on completion text.
    from tokenizers import Tokenizer
    data = Path(path).read_bytes()
    tok = Tokenizer.from_str(data.decode())
    tok.no_truncation()
    tok.no_padding()
    return lambda text: tok.encode(text, add_special_tokens=False).ids, sha(data)


def verified_ids(encode, text, committed, usage=None):
    require(isinstance(text, str) and text.strip(), "empty output")
    ids = encode(text)
    require(ids and isinstance(committed, list) and ids == committed, "tokenizer/commit mismatch")
    for token in committed:
        integer(token, 0, 2**32-1)
    if usage is not None:
        require(integer(usage) == len(ids), "usage mismatch")
    return ids


def sanity(text, ids, needle=None):
    require(text.strip() and "\ufffd" not in text and "\0" not in text, "degenerate text")
    if needle is not None:
        require(needle and needle in text, "needle missed")
    require(ids and (len(ids) < 12 or len(set(ids)) >= 3), "collapsed output")
    for data in (ids, re.findall(r"\w+|[^\w\s]", text.casefold())):
        for width in range(1, min(64, len(data)//4)+1):
            # Four adjacent copies, anywhere, with a minimum eight-token span.
            run = 0
            for i in range(width, len(data)):
                run = run + 1 if data[i] == data[i-width] else 0
                require(run < max(width*3, 8-width), "repetition loop")


def invoke(command, payload, timeout):
    """One process per trial. The adapter owns abort, drain and teardown."""
    import json
    proc = subprocess.run(command, input=json.dumps(payload, allow_nan=False), text=True,
                          stdout=subprocess.PIPE, check=True, timeout=timeout)
    return loads(proc.stdout)

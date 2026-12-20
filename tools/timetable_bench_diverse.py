"""Compare repeated and diverse decode prompts with RAW phase markers and no 64K extension."""
import concurrent.futures
import http.client
import json
import sys
import time
from pathlib import Path

root = Path(sys.argv[1])


DIVERSE = (
    "In Rust, why can a systems programmer share an Arc across threads but not an Rc? Show a short example.",
    "Write a Python asyncio coroutine that runs three tasks concurrently and cleans up when one fails.",
    "Trace the electron movement in an aldol addition and describe how the carbon skeleton changes.",
    "Derive the geometric meaning of a matrix determinant using two vectors in the plane.",
    "How did the invention of Hangul affect literacy and politics in Joseon Korea?",
    "Given a SQL table of orders, design a composite index for filtering by customer and sorting by date.",
    "Walk a French culinary apprentice through the steps of making a smooth sauce béarnaise.",
    "What can the light curve of a Type Ia supernova tell astronomers about cosmic expansion?",
    "Draft a plain English force majeure clause for a contract between a supplier and a retailer.",
    "A TCP sender receives three duplicate acknowledgments. Describe fast retransmit and congestion recovery.",
    "Convert a tiny if-else assignment into compiler SSA form and explain the phi node at the join.",
    "Harmonize a descending C major scale in four voices and describe your chord choices.",
    "Follow a naive B cell from antigen recognition to antibody production in a lymph node.",
    "Why might a central bank raise interest rates during a supply shock? Discuss macroeconomic tradeoffs.",
    "Outline how Kubernetes rolls out a Deployment while keeping its Service available to clients.",
    "Compare digital signatures and message authentication codes for verifying software releases.",
    "Describe how stomata regulate water loss and carbon dioxide uptake in a desert plant.",
    "Design a game physics routine for a bouncing ball that avoids tunneling through a thin wall.",
    "Compose a sonnet in iambic pentameter about the last train leaving a snowy station.",
    "Prepare journal entries for prepaid insurance and the monthly adjusting entry with sample amounts.",
    "Explain photon antibunching in quantum optics using a single emitter and two detectors.",
    "During a network partition, how does Raft maintain consensus when a leader loses its majority?",
    "Read the geological history of a canyon from tilted sedimentary beds and a horizontal unconformity.",
    "Sketch a passive cooling plan for a courtyard house in a hot dry climate using architectural features.",
    "Contrast phonemes and allophones with examples from two languages and explain minimal pairs.",
    "Solve inverse kinematics for a planar robot arm with two links and describe its singular configurations.",
    "What observations help a veterinarian distinguish a cat with asthma from one with a hairball?",
    "Interpret the weather signs of wind shear on final approach from an aviation meteorologist's perspective.",
    "Compare oxidation and reduction firing for copper glazes in a ceramic kiln.",
    "Use a classroom example to distinguish negative reinforcement from punishment in behavioral psychology.",
    "A ship jettisons cargo to save the voyage. Explain general average under maritime law.",
    "Describe how extreme ultraviolet lithography transfers a semiconductor mask pattern into photoresist.",
)


def request(prompt, tokens, prefill=False):
    conn = http.client.HTTPConnection('127.0.0.1', 18825, timeout=300)
    data = dict(model='qwen3.8-flash-next', messages=[dict(role='user', content=prompt)],
                max_tokens=tokens, temperature=0, stream=True, stream_options=dict(include_usage=True))
    if prefill:
        data['chat_template_kwargs'] = dict(enable_thinking=False)
    try:
        conn.request('POST', '/v1/chat/completions', json.dumps(data),
                     {'Content-Type': 'application/json', 'Authorization': 'Bearer local',
                      'X-Hdlab-Kv-Policy': 'ephemeral'})
        res = conn.getresponse()
        if res.status != 200:
            raise RuntimeError((res.status, res.read(400)))
        usage = {}
        for line in res:
            if not line.startswith(b'data:'):
                continue
            body = line[5:].strip()
            if body == b'[DONE]':
                return usage
            event = json.loads(body)
            if event.get('error'):
                raise RuntimeError(event['error'])
            usage = event.get('usage') or usage
        raise RuntimeError('incomplete SSE response')
    finally:
        conn.close()


def now():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)


with (root / 'phases.tsv').open('w') as out:
    def phase(label, jobs):
        start = now()
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            results = [f.result() for f in [pool.submit(request, *j) for j in jobs]]
        end = now()
        print(label, start, end, sep='\t', file=out, flush=True)
        print(label, 'requests', len(results), 'elapsed_s', (end-start)/1e9,
              'first_usage', results[0], flush=True)

    for i in range(2):
        phase('warmup', [(f'Reply OK {i}.', 8)])
    for _ in range(3):
        phase('c=1', [('Explain step by step why deterministic checksums catch silent memory corruption in storage engines.', 64)])
    c = 32
    phase('c=32', [(f'Worker {j} of {c}: explain atomic crash recovery in WAL databases concisely.', 64)
                   for j in range(c)])
    phase('c=32_diverse', [(prompt, 64) for prompt in DIVERSE])
    lines = [f'Log[prefill_16k] id={i:06d} val={(i*17+3)%997} status=OK batch={(i//16):04d}.' for i in range(612)]
    lines[306] = 'CRITICAL_RECORD: ARCHIVE_CODE=7391 POLICY_LIMIT=420.'
    phase('16K Prefill', [('\n'.join(lines) + '\nExtract ARCHIVE_CODE and POLICY_LIMIT as JSON.', 32, True)])

"""Phase C timing attribution and per-change evidence requirements."""
from p0_common import GIB, LIMITS, QWEN_TABLE, integer, number, percentiles, require

C = LIMITS["phase_c"]
B = LIMITS["phase_b"]
CONCURRENCY = (1, 8, 16, 24, 32)
KERNELS = {"fitq_tile", "fitq_group", "epilogue", "occupancy", "qsa_gather",
           "gdn_scan", "gdn_chunk", "head_fusion", "head_codec", "sampling"}
DRAFT = {"draft", "draft_k", "throttle", "draft_vocab"}
CHANGES = KERNELS | DRAFT | {"vision", "table_mode", "transport", "dma", "graphs"}
COHORTS = {"idle", "decode", "table_gather", "simultaneous", "tp_traffic", "shared_root_tp2",
           "cold_table", "32k_exact_prefetch_miss"}
CALIBRATION = {"pairwise_link", "peer_copy", "contiguous_dma", "tp4_h5120_m48",
               "small_decode", "47", "48", "49", "64", "65", "max_prompt"}


def union(spans):
    right = total = 0
    for a, b in sorted(spans):
        total += max(0, b - max(a, right))
        right = max(right, b)
    return total


def attribution(rounds):
    require(rounds, "missing CUDA rounds")
    ledger = []
    seen = set()
    for r in rounds:
        rid = integer(r["round"])
        require(rid not in seen and r["complete"] is True, "duplicate or incomplete round")
        seen.add(rid)
        wall = integer(r["wall_ns"], 1)
        functional = integer(r["functional_ns"], 1, wall)
        envelope = integer(r["device_ns"], 1)
        row = dict(schema="hdlab.cuda-round-attribution.v1", round=rid, wall_ns=wall,
                   functional_ns=functional, device_ns=envelope)
        for side, limit in (("device", envelope), ("host", wall)):
            events = r[side]
            require(events, "no timing events")
            spans = {}
            for e in events:
                start = integer(e["begin_ns"], 0, limit)
                end = integer(e["end_ns"], start, limit)
                require(e["stage"], "unnamed event")
                spans.setdefault(e["stage"], []).append((start, end))
            covered = union(span for group in spans.values() for span in group)
            row[side+"_by_stage_ns"] = {k: union(v) for k, v in spans.items()}
            row[side+"_union_ns"] = covered
            row[side+"_gap_ns"] = limit-covered
        ledger.append(row)
    return ledger


def prefill(rows, length, drafted):
    """Cold, independent prompt. Reject dropped events, cache hits and duplicate coverage."""
    cursor = tail = 0
    result = []
    for idx, r in enumerate(rows):
        require(r["sequence"] == idx and r["complete"] is True and r["dropped_stages"] == 0,
                "missing or incomplete stage")
        integer(r["rss_bytes"], 1)
        integer(r["physical_peak_bytes"], 1)
        require(r["graph_mode"] == "eager" and r["restored_tokens"] == 0 and r["fresh"] is True,
                "restored or captured cold request")
        stage = r["stage"]
        require((stage == "restore") == (idx == 0), "cold restoration record")
        if stage == "target_chunk":
            require(r["start_token"] == cursor and r["event_status"] == "complete", "chunk gap")
            cursor += integer(r["rows"], 1)
        if stage == "trailing_absorb":
            require(r["start_token"] == length-1 and r["rows"] == 1, "invalid trailing absorb")
            tail += 1
        if stage == "drafter_absorb":
            require(drafted and integer(r["start_token"])+integer(r["rows"], 1) < length,
                    "absorb overlaps final token")
        if r["event_status"] == "complete":
            integer(r["cuda_event_ns"])
        else:
            require(r["event_status"] == "not_launched", "pending event")
        result.append(dict(r, schema="hdlab.cuda-prefill-stage.v1"))
    require(cursor == length > 0 and tail == int(drafted), "cold prompt coverage")
    return result


def eligibility(variable, control, new, workloads, variants):
    require(variable in CHANGES and set(control) == set(new) and
            {k for k in control if control[k] != new[k]} == {variable}, "change exactly one variable")
    require(control["vision"] == "off" and control["graphs"] == [] and control["table_mode"] == "ram",
            "freeze eager text/RAM baseline")
    if variable in DRAFT - {"draft"}:
        require(control["draft"] not in ("on", "off", "", None), "name bound strategy before tuning")
    else:
        require(control["draft"] == "off", "freeze draft-off baseline")
    if variable == "draft":
        require(new["draft"] in ("suffix", "mtp.fitq", "mtp.vxd", "dflash2", "native_mtp"), "name drafter")
    if variable == "draft_vocab":
        require(control["draft"] in ("mtp.fitq", "mtp.vxd") and control[variable] == 248320, "MTP only")
        integer(new[variable], 32768, 65536)
    if variable == "vision":
        require(new[variable] in ("bf16", "int8"), "vision recipe")
    if variable == "table_mode":
        require(set(variants) == {"nvme-cache-16", "nvme-cache-24"}, "test both RowCache sizes separately")
    if variable == "head_fusion":
        require(new[variable] in ("online_topk", "online_argmax"), "fused main head")
    if variable == "head_codec":
        require({control[variable], new[variable]} == {"t6", "q8"}, "head codec")
    if variable == "graphs":
        buckets = new[variable]
        integer(len(buckets), C["graph_decode_buckets_min"], C["graph_decode_buckets_max"])
        require(sorted(set(buckets)) == buckets and all(integer(b, 1) for b in buckets), "decode buckets")
    if variable == "transport":
        require(control[variable] == "bf16_p2p" and set(variants) == {"rs_ag", "int8"},
                "compare all three TP2 modes")
        require({"decode", "prefill"} <= {w["kind"] for w in workloads}, "TP2 shape sweep")
    if variable == "dma":
        require(control[variable] == "off" and variants == ["continuous", "scattered", "coalesced", "staged"],
                "DMA ordering")
        require({(d, s) for d in ("H2D", "D2H") for s in COHORTS} <=
                {(w["direction"], w["cohort"]) for w in workloads}, "DMA cohort coverage")
    points = {w["c"] for w in workloads}
    needed = set(CONCURRENCY)
    if variable == "draft_vocab":
        needed = {1, 8}
    if variable in ("head_fusion", "head_codec"):
        needed = {16, 24, 32}
    if variable not in ("transport", "dma"):
        require(needed == points, "concurrency sweep")
    require(len({w["name"] for w in workloads}) == len(workloads) and workloads, "duplicate workload")
    for w in workloads:
        integer(w["c"], 1)
        integer(w["seed"])
        integer(w["context"], 1)
        integer(w["output_tokens"], 2)
        require(w["arrival_trace"] and w["prompt"] and w["needle"] and w["needle"] in w["prompt"],
                "missing locked trace, prompt or needle")


def evidence(variable, config, work, r, candidate):
    """Reject invalid evidence before computing ratios. Return cohort-specific derived metrics."""
    require(r["phase_b_pass"] is True and r["unresolved_p0"] == 0 and r["inventory_pass"] is True,
            "Phase B correctness/resource/inventory evidence")
    for k in ("spill_store_bytes", "spill_load_bytes", "post_seal_alloc_bytes", "resident_major_faults_after_warmup"):
        require(integer(r[k]) <= B[k], k)
    for key, limit in LIMITS["exact"].items():
        require(integer(r["exact"][key]) <= limit, key)
    require(r["main_vocab"] == 248320 and r["sampling"] in ("gpu_staged_topk", "gpu_gumbel_max")
            and r["verify_attention"] == "decode", "full verification and GPU sampling")
    require(r["shutdown"] == ["abort", "drain", "stop"], "unclean shutdown")
    require(r["context"] >= work["context"] and integer(r["active"]) == work["c"], "unmatched admission")
    integer(r["max_admission"], work["c"])
    integer(r["pages"], 1)
    integer(r["refills"])
    peak = max(integer(r["init_peak"], 1), integer(r["serve_peak"], 1))
    require(peak + integer(r["guard"]) <= integer(r["usable"], 1), "rank peak")
    if config["vision"] == "off" and config["draft"] == "off":
        for k in ("disabled_device_bytes", "disabled_host_bytes", "disabled_scratch_bytes",
                  "disabled_extra_instructions", "disabled_extra_launches"):
            require(integer(r[k]) == B[k], k)
    if variable == "vision" and candidate:
        for key in ("image_preencode_ms", "multimodal_ttft_ms"):
            number(r[key])
    if config["draft"] != "off":
        require(r["bound_strategy"] == config["draft"] and r["acceptance_by_depth"], "drafter evidence")
        for rate in r["acceptance_by_depth"]:
            require(number(rate) <= 1, "acceptance rate")
        integer(r["wasted_nodes"])
        number(r["ms_per_committed_token"])
        if variable == "draft_vocab":
            require(r["draft_vocab"] == config[variable], "pruning bypassed")
    if variable == "table_mode":
        for k in ("resident_bytes", "ssd_reads", "shm_headroom"):
            integer(r[k])
        for k in ("hit_rate", "prefetch_usefulness"):
            require(number(r[k]) <= 1, k)
        if candidate:
            require(r["cache_bytes"] == int(config[variable].split("-")[-1])*GIB, "wrong cache cap")
        else:
            require(r["resident_bytes"] >= QWEN_TABLE and r["ssd_reads"] == 0, "RAM control")
    if variable in ("dma", "transport"):
        require(CALIBRATION <= set(r["calibration"]), "link/shape calibration missing")
    if variable == "transport":
        require(r["model"] == "glm5_next" and len(set(r["physical_pair"])) == 2 and
                r["physical_pair"] == r["conditions"]["physical_pair"] and
                r["numerical_pass"] is True and r["backpressure_pass"] is True, "TP2 evidence")
        rs = config[variable] == "rs_ag"
        expected = "bf16_p2p" if rs and (work["kind"] != "prefill" or work["rows"] < 64) else config[variable]
        require(r["executed_transport"] == expected, "wrong TP2 dispatch")
    result = {}
    if variable == "dma" and candidate:
        for k in ("transfers", "bytes"):
            integer(r[k], 1)
        for k in ("GB_s", "cpu_staging_ms", "dma_ms", "queue_ms", "delta_prefill_ms", "resume_ttft_ms"):
            number(r[k])
        samples = r["all_rank_ready_ms"]
        require(all(len(t) == r["conditions"]["ranks"] for t in samples), "missing ready rank")
        ready = percentiles([max(number(v) for v in t) for t in samples])
        result["ready_ms"] = ready
        named = work["cohort"] == "32k_exact_prefetch_miss" and work["direction"] == "H2D"
        if named:
            require(r["cut"] == 32768 and r["prefetched"] is False and r["shared_pages"] == 0
                    and r["bytes"] >= 583630848, "not an exact cold restore")
        result["sub50_eligible"] = named and ready["p99"] < C["restore_claim_p99_ms_exclusive"]
    if variable == "graphs" and candidate:
        require(r["buckets"] == config["graphs"] and r["captured_before_seal"] is True and
                r["graph_modes"] == ["decode"] and r["graph_eager_diff"] == C["graph_eager_diff"]
                and integer(r["graph_F_bytes"], 1) <= integer(r["F"], 1), "graph admission")
        checks = {"alternate_eager", "generations", "slot_churn", "partial_pages", "cow", "odd_even",
                  "capture_failure_group_fallback", "invalidate_model", "invalidate_layout",
                  "invalidate_workspace", "invalidate_generation", "prefill_eager", "mixed_eager",
                  "recurrence_eager", "verify_eager", "unknown_eager"}
        require(checks <= set(r["tested"]) and {"fitq_moe", "lm_head", "qsa", "gdn"} <= set(r["sass"]),
                "graph matrix or SASS coverage")
    return result

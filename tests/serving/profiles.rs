#![deny(warnings)]
use hdlab_core::{planner::*, state::*};
use hdlab_sys::{DeviceC, RankCapsC};
use hdlab_worker::profile::{QWEN_DRAFT_K, profile_kv};

pub const QWEN_STATE: u64 = 4 * (36 * 48 * 128 * 128 + 36 * 3 * 10240 + 9 * 10240 + 12 * 4 * 128);
pub const QWEN_PLE: u64 = 320_001_536 * 162;

#[test]
fn ledger_and_profiles() {
    let cases = [
        include_str!("../../configs/qwen38_fitq10_tp1_p1.toml"),
        include_str!("../../configs/qwen38_fitq10_tp1_p2_mtp.toml"),
        include_str!("../../configs/qwen38_fitq10_tp1_p3_vision.toml"),
    ];
    assert_eq!((QWEN_PLE, QWEN_STATE), (51_840_248_832, 118_063_104));
    for (i, text) in cases.iter().enumerate() {
        let p = Profile::load(text).unwrap();
        let kv = profile_kv(&p).unwrap();
        let stride = kv.kv_tok().unwrap() * 64;
        assert_eq!(stride, if i == 0 { 897024 } else { 971776 });
        let d = DeviceC {
            total_bytes: 80 * GIB,
            available_bytes: 80 * GIB,
            ..Default::default()
        };
        let r = RankCapsC {
            W: 655 * GIB / 10 + [0, 1760, 2210][i] * GIB / 1000,
            F: 14 * GIB / 10,
            S_slot: QWEN_STATE,
            page_tokens: 64,
            kv_bytes_per_token: stride / 64,
            page_bytes: stride,
            page_align: 64,
            state_align: 64,
            usable_bytes: d.total_bytes,
            ..Default::default()
        };
        let slots = Slots {
            n_active: 16,
            n_pm: 1,
            n_transit: 1,
            n_verify_cap: p.n_verify_cap,
        };
        let b = rank_budget(slots, kv, d.total_bytes, &d, &r).unwrap();
        assert_eq!(b.s, QWEN_STATE * if i == 0 { 18 } else { 22 });
        assert_eq!((b.residual * 1000 + GIB / 2) / GIB, [11121, 8921, 8471][i]);
        assert_eq!(b.page_limit, b.residual / stride);
        let excessive = Kv {
            separate_draft: 80 * GIB,
            ..kv
        };
        assert!(rank_budget(slots, excessive, d.total_bytes, &d, &r).is_err());
    }
    let d = DeviceC {
        total_bytes: 80 * GIB,
        available_bytes: 80 * GIB,
        ..Default::default()
    };
    let r = RankCapsC {
        W: 74024 * GIB / 1000,
        F: 3 * GIB / 2,
        S_slot: 27 * GIB / 100,
        page_tokens: 64,
        kv_bytes_per_token: 520,
        page_bytes: 520 * 64,
        page_align: 64,
        state_align: 64,
        usable_bytes: d.total_bytes,
        ..Default::default()
    };
    assert!(
        rank_budget(
            Slots {
                n_active: 16,
                n_pm: 1,
                n_transit: 1,
                n_verify_cap: 0
            },
            Kv {
                target: 520,
                ..Default::default()
            },
            d.total_bytes,
            &d,
            &r
        )
        .is_err()
    );
}
#[test]
fn precision_and_admission_profile_gates() {
    let text = include_str!("../../configs/qwen38_fitq10_tp1_p2_mtp.toml");
    let old = Profile::load(text.split("min_free_kv_pct_new").next().unwrap()).unwrap();
    assert_eq!(old.execution, Execution::default());
    assert_eq!(old.execution.cp_kv_degree, 1);
    assert_eq!(old.execution.attn_kv_shard_mode, AttnKvShardMode::TpSharded);
    let split = Profile::load(
        &text
            .replace("tp = 1", "tp = 2")
            .replace("cp_kv_degree = 1", "cp_kv_degree = 2")
            .replace("tp_sharded", "cp_kv_split"),
    )
    .unwrap();
    assert_eq!(split.execution.cp_kv_degree, 2);
    assert_eq!(
        split.execution.attn_kv_shard_mode,
        AttnKvShardMode::CpKvSplit
    );
    assert_eq!(profile_kv(&old).unwrap().target, 12 * 1168);
    assert!(old.throttle(QWEN_DRAFT_K).is_some());
    let bf16 = Profile::load(&text.replace("rht_int8_kv", "bf16")).unwrap();
    assert_eq!(
        profile_kv(&bf16).unwrap().kv_tok().unwrap(),
        13 * (2048 + 128)
    );
    assert_eq!(old.execution.kv_format, KvFormat::RhtInt8Kv);
    assert_eq!(old.execution.draft_kv_format, KvFormat::RhtInt8Kv);
    assert_eq!(old.execution.draft_window_cap, 4096);
    assert_eq!(old.execution.draft_sink_tokens, 16);
    assert!(old.execution.v_rot_enabled && !old.execution.draft_kv_offload);
    let hw = text.replace("rht_int8_kv", "fp8_e4m3") + "\nhw_fp8 = true\n";
    assert_eq!(
        Profile::load(&hw).unwrap().execution.kv_format,
        KvFormat::Fp8E4m3
    );
    let k = text
        .replace("rht_int8_kv", "rht_int8_k")
        .replace("window_cap = 4096", "window_cap = 2048")
        .replace("sink_tokens = 16", "sink_tokens = 0");
    assert_eq!(
        Profile::load(&k).unwrap().execution.kv_format,
        KvFormat::RhtInt8K
    );
    let fast = Profile::load(
        &text
            .replace("strict", "fast")
            .replace("fast_math = false", "fast_math = true"),
    )
    .unwrap();
    assert_eq!(fast.execution.exec_mode, ExecMode::Fast);
    assert!(fast.execution.fast_math);
    let compact = Profile::load(&text.replace(
        r#"linear_state_dtype = "fp32""#,
        r#"linear_state_dtype = "bf16""#,
    ))
    .unwrap();
    assert_eq!(compact.execution.linear_state_dtype, LinearStateDtype::Bf16);
    let original = Profile::load(text).unwrap().execution;
    assert_eq!(compact.execution.kv_format, original.kv_format);
    assert_ne!(
        BundleHeader::new(1, 1, 1, compact.execution),
        BundleHeader::new(1, 1, 1, original)
    );
    for (before, after) in [
        (
            "linear_state_dtype = \"fp32\"",
            "linear_state_dtype = \"fp16\"",
        ),
        ("rht_int8_kv", "fp8_e4m3"),
        (
            "draft_kv_format = \"rht_int8_kv\"",
            "draft_kv_format = \"fp8_e4m3\"",
        ),
        ("window_cap = 4096", "window_cap = 2047"),
        ("window_cap = 4096", "window_cap = 4097"),
        ("sink_tokens = 16", "sink_tokens = 8"),
        ("rht_int8_kv", "int8"),
        ("rht_int8_kv", "q4"),
        ("strict", "turbo"),
        ("fast_math = false", "fast_math = true"),
        ("router_precision = \"fp32\"", "router_precision = \"bf16\""),
        ("pct_new = 20", "pct_new = 101"),
        ("pct_long_ctx = 5", "pct_long_ctx = 21"),
        ("pct_new", "pct_typo"),
        ("cp_kv_degree = 1", "cp_kv_degree = 2"),
        ("cp_kv_degree = 1", "cp_kv_degree = 0"),
        ("tp_sharded", "unknown_mode"),
    ] {
        assert!(
            Profile::load(&text.replace(before, after)).is_err(),
            "{after}"
        );
    }
}

#[test]
fn explicit_decode_graphs() {
    let text = include_str!("../../configs/qwen38_fitq10_tp1_p1.toml");
    assert_eq!(Profile::load(text).unwrap().graph_rows, [0, 0]);
    let strict = text
        .replace("n_active = 16", "n_active = 32")
        .replace("graph_count = 0", "graph_count = 2\ngraph_rows = [1, 32]");
    assert!(Profile::load(&strict).is_err());
    let mut p = Profile::load(&strict.replace("strict", "fast")).unwrap();
    assert_eq!(p.graph_rows, [1, 32]);
    for (count, rows) in [
        (0, [1, 0]),
        (1, [1, 2]),
        (2, [0, 1]),
        (2, [1, 33]),
        (2, [1, 1]),
        (3, [1, 2]),
    ] {
        p.graph_count = count;
        p.graph_rows = rows;
        assert!(p.validate().is_err());
    }
    p.graph_count = 1;
    p.graph_rows = [32, 0];
    p.validate().unwrap();
    p.graph_count = 2;
    p.graph_rows = [1, 32];
    p.n_verify_cap = 1;
    p.drafter_path = Some("drafter.fitq".into());
    p.draft = "dspark".into();
    p.validate().unwrap();
    p.draft = "external-mtp".into();
    assert!(p.validate().is_err());
}

#[test]
fn deepseek_native_stride_and_verify_limits() {
    let mut p = Profile::load(include_str!(
        "../../configs/deepseek_v41_fitq_hybrid_tp3.toml"
    ))
    .unwrap();
    for mode in ["hybrid", "nvme-cache", "ram"] {
        p.table_mode = mode.into();
        let kv = profile_kv(&p).unwrap();
        assert_eq!((kv.target, kv.draft, kv.separate_draft), (1130, 0, 0));
    }
    let mode = hdlab_worker::dspark::draft_mode_code(&p.draft).unwrap();
    assert_eq!((mode.draft_mask, mode.max_k, mode.block_rows), (8, 5, 6));
    assert_eq!(p.throttle(7).unwrap().limits.max_k, 5);
    p.draft = "off".into();
    p.n_verify_cap = 0;
    assert_eq!(profile_kv(&p).unwrap().kv_tok().unwrap(), 1130);
}

#[test]
fn deepseek_reference_profiles_and_long_drafts() {
    use hdlab_core::launch::Launch;
    use hdlab_worker::dspark::profile_draft_mode;
    for (source, tp, quant, active) in [
        (
            include_str!("../../configs/deepseek_v41_fitq20_tp2.toml"),
            2,
            "fitq20",
            64,
        ),
        (
            include_str!("../../configs/deepseek_v41_mxfp4_tp4.toml"),
            4,
            "mxfp4_fp8",
            32,
        ),
    ] {
        let mut p = Profile::load(source).unwrap();
        assert_eq!((p.tp, p.quant.as_str(), p.n_active), (tp, quant, active));
        if tp == 2 {
            assert_eq!(p.moe_balance, "column_split");
            assert!(!p.no_learn() && !p.varlen_verify_budget);
            assert_eq!((p.n_verify_cap, p.dead_row_tau), (0, 0.));
            // Exercise the opt-in reference lane with the same checks as TP4.
            p = Profile::load(
                &source
                    .replace("prompt_lookup = false", "prompt_lookup = true")
                    .replace("suffix_draft = false", "suffix_draft = true")
                    .replace("token_recycle = false", "token_recycle = true")
                    .replace("varlen_verify_budget = false", "varlen_verify_budget = true")
                    .replace("n_verify_cap = 0", "n_verify_cap = 8"),
            )
            .unwrap();
        } else {
            assert_eq!(p.moe_balance, "ep");
        }
        assert_eq!((p.n_pm, p.n_transit, p.n_verify_cap), (1, 2, 8));
        assert_eq!(
            (p.chunk_tokens, p.boundary, p.min_context),
            (2048, 512, 4096)
        );
        assert_eq!(p.min_kv_pool_tokens(), (active as u64 + 3) * 4096);
        assert_eq!(p.prefix_cache_mode, Some(PrefixCacheMode::VramRam));
        assert_eq!(p.max_model_len, None);
        assert_eq!(p.draft, "off");
        assert!(p.prompt_lookup && p.suffix_draft && p.token_recycle);
        assert!(p.varlen_verify_budget && p.ram_kv_offload);
        assert_eq!(p.dead_row_tau, 0.05);
        assert_eq!(profile_draft_mode(&p).unwrap().max_k, p.draft_max_k);
        assert_eq!(profile_kv(&p).unwrap().kv_tok().unwrap(), 1130);
        assert!(p.throttle(63).is_some());
        p.max_kv_tokens = Some(1_048_576);
        p.n_verify_cap = 8;
        p.drafter_path = Some("/weights/draft".into());
        for mode in ["dflash2", "eagle3"] {
            p.draft = mode.into();
            for depth in [15, 63] {
                p.draft_max_k = depth;
                let launch = Launch::Profile {
                    profile: Box::new(p.clone()),
                    checkpoint: Some("/weights/model".into()),
                };
                launch.validate(tp, active).unwrap();
                let restored = Launch::decode(&launch.encode().unwrap()).unwrap();
                let profile = restored.profile().unwrap();
                assert_eq!(profile.draft_max_k, depth);
                assert_eq!(profile.max_kv_tokens, Some(1_048_576));
                assert_eq!(profile_kv(profile).unwrap().kv_tok().unwrap(), 1130);
                let code = profile_draft_mode(profile).unwrap();
                assert_eq!(
                    (code.draft_mask, code.max_k, code.block_rows),
                    (8, depth, depth + 1)
                );
                assert_eq!(
                    profile.throttle(63).unwrap().limits.depth(1, 0, false),
                    depth
                );
            }
        }
    }
}

#[test]
fn independent_copy_capacity_and_target_only_lookups() {
    use hdlab_worker::dspark::profile_draft_mode;
    let text = include_str!("../../configs/deepseek_v41_fitq20_tp2.toml");
    let p = Profile::load(&format!("{text}\ncopy_verify=true\ndraft_max_k=15")).unwrap();
    assert_eq!(p.draft, "off");
    assert_eq!(p.draft_max_k, 15);
    let mode = profile_draft_mode(&p).unwrap();
    assert_eq!(
        (mode.native_mode, mode.draft_mask, mode.block_rows),
        ("off", 8, 64)
    );
    let launch = hdlab_core::launch::Launch::Profile {
        profile: Box::new(p.clone()),
        checkpoint: Some("/weights".into()),
    };
    let manifest = String::from_utf8(launch.manifest().unwrap()).unwrap();
    for field in [
        r#""drafter":"off""#,
        r#""draft":"off""#,
        r#""target_verify":true"#,
        r#""draft_max_k":63"#,
        r#""draft_proposal_max_k":15"#,
    ] {
        assert!(manifest.contains(field), "{field}");
    }
    assert!(!manifest.contains("drafter_path"));
    assert_eq!(
        p.throttle(p.verify_depth())
            .unwrap()
            .limits
            .depth(1, 0, false),
        63
    );
    assert_eq!(profile_kv(&p).unwrap().separate_draft, 0);
    for bad in [
        "relax_logit_delta=nan",
        "draft_fuzzy_js=-0.1",
        "relax_topk=21",
        "dbo_min_rows=0",
        "priority_sm_pct=101.0",
        "moe_min_experts=0",
        "drafter_ko=' '",
        "cp_kv_degree=4",
    ] {
        assert!(Profile::load(&format!("{text}\n{bad}")).is_err(), "{bad}");
    }
}

#[test]
fn deepseek_primary_path_matches_kind() {
    let text = include_str!("../../configs/deepseek_v41_fitq20_tp2.toml");
    assert!(!Profile::load(text).unwrap().priority_chain());
    for (kind, right, wrong) in [
        ("dflash2", "drafter_ko", "drafter_batch"),
        ("eagle3", "drafter_batch", "drafter_ko"),
    ] {
        let base = text
            .replace("draft = \"off\"", &format!("draft = '{kind}'"))
            .replace("n_verify_cap = 0", "n_verify_cap = 4");
        let general = base
            .replace("prompt_lookup = true", "prompt_lookup = false")
            .replace("suffix_draft = true", "suffix_draft = false")
            .replace("token_recycle = true", "token_recycle = false")
            .replace(
                "varlen_verify_budget = true",
                "varlen_verify_budget = false",
            );
        for extra in [
            "",
            "green_ctx=true",
            "drafter_ko='/ko'",
            "green_ctx=true\ndrafter_ko='/ko'",
        ] {
            let p = Profile::load(&format!("{general}\ndrafter_path='/primary'\n{extra}")).unwrap();
            assert!(!p.no_learn() && p.spec_planning());
            assert_eq!(p.priority_chain(), kind == "dflash2" || !extra.is_empty());
        }
        let mismatch = format!("{base}\n{wrong}='/wrong'");
        let err = Profile::load(&mismatch).unwrap_err().to_string();
        assert!(err.contains(kind) && err.contains(right), "{err}");
        let both = format!("{mismatch}\n{right}='/correct'");
        assert_eq!(
            Profile::load(&both).unwrap().drafter_path.as_deref(),
            Some("/correct")
        );
        let explicit = format!("{both}\ndrafter_path='/primary'");
        assert_eq!(
            Profile::load(&explicit).unwrap().drafter_path.as_deref(),
            Some("/primary")
        );
    }
}

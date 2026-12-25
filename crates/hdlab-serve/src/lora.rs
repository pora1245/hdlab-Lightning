use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{fs, path::Path};

pub const MAX_LORA_SLOTS: usize = 16;
#[derive(Serialize)]
pub struct Adapter {
    pub name: String,
    pub slot_id: u16,
    rank: u32,
    alpha: f32,
    #[serde(skip)]
    pub scaling: f32,
}
#[derive(Deserialize)]
struct Config {
    r: u32,
    lora_alpha: f32,
    use_rslora: Option<bool>,
    use_dora: Option<bool>,
    alpha_pattern: Option<serde_json::Map<String, serde_json::Value>>,
    rank_pattern: Option<serde_json::Map<String, serde_json::Value>>,
}

pub fn registry(spec: &str) -> Result<Vec<Adapter>> {
    let mut list = Vec::<Adapter>::new();
    for item in spec.split(',') {
        let (name, path) = item
            .split_once('=')
            .context("expected LoRA name=/absolute/path")?;
        ensure!(
            list.len() < MAX_LORA_SLOTS
                && (1..=64).contains(&name.len())
                && name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
                && !list.iter().any(|a| a.name == name),
            "invalid, duplicate or excess LoRA {name}"
        );
        let path = Path::new(path);
        ensure!(
            path.is_absolute() && path.join("adapter_model.safetensors").is_file(),
            "invalid LoRA directory for {name}"
        );
        let c: Config = serde_json::from_slice(&fs::read(path.join("adapter_config.json"))?)?;
        ensure!(
            (1..=128).contains(&c.r) && c.lora_alpha.is_finite(),
            "invalid LoRA rank or alpha"
        );
        ensure!(
            c.use_dora != Some(true),
            "LoRA use_dora=true is unsupported"
        );
        ensure!(
            c.alpha_pattern.is_none_or(|p| p.is_empty()),
            "LoRA alpha_pattern must be empty"
        );
        ensure!(
            c.rank_pattern.is_none_or(|p| p.is_empty()),
            "LoRA rank_pattern must be empty"
        );
        let rank = c.r as f32;
        list.push(Adapter {
            name: name.into(),
            slot_id: list.len() as u16 + 1,
            rank: c.r,
            alpha: c.lora_alpha,
            scaling: c.lora_alpha
                / if c.use_rslora == Some(true) {
                    rank.sqrt()
                } else {
                    rank
                },
        });
    }
    Ok(list)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        model::Model,
        request::{Request, prepare_with_loras},
        vision::Bounds,
    };

    #[test]
    fn selection_rounds_before_cache_scoping() -> Result<()> {
        let model = Model::mock()?;
        let adapters = [Adapter {
            name: "alpha".into(),
            slot_id: 1,
            rank: 16,
            alpha: 24.,
            scaling: 1.5,
        }];
        let prepare = |name: Option<&str>, scale| {
            prepare_with_loras(
                &adapters,
                Request {
                    prompt: Some("hello".into()),
                    lora: name.map(String::from),
                    lora_scale: scale,
                    ..Default::default()
                },
                false,
                &model,
                Bounds::default(),
                4096,
            )
        };
        for (scale, milli) in [
            (None, 1000),
            (Some(0.7004), 700),
            (Some(1.2006), 1201),
            (Some(2.), 2000),
        ] {
            let req = prepare(Some("alpha"), scale)?;
            assert_eq!(req.lora_pack, 1 | (milli << 16));
            assert_eq!(req.lora_key, Some(format!("__lora:alpha:{milli}")));
        }
        for req in [
            prepare(None, Some(1.2))?,
            prepare(Some("alpha"), Some(0.0004))?,
        ] {
            assert_eq!((req.lora_pack, req.lora_key), (0, None));
        }
        assert!(prepare(Some("other"), Some(0.)).is_err());
        for scale in [-0.1, 2.01, f32::NAN, f32::INFINITY] {
            assert!(prepare(None, Some(scale)).is_err());
        }
        Ok(())
    }

    #[test]
    fn registry_preserves_order_and_rejects_ambiguous_entries() -> Result<()> {
        let path = std::env::temp_dir().join(format!("hdlab-lora-{}", std::process::id()));
        fs::create_dir(&path)?;
        fs::write(
            path.join("adapter_config.json"),
            r#"{"r":7,"lora_alpha":3.5}"#,
        )?;
        fs::write(path.join("adapter_model.safetensors"), [])?;
        let item = |name: &str| format!("{name}={}", path.display());
        let list = registry(&format!("{},{}", item("z"), item("A_2-")))?;
        assert_eq!(list[0].name, "z");
        assert_eq!(list[1].slot_id, 2);
        for name in ["", "a b", "a.b", "é", &"a".repeat(65)] {
            assert!(registry(&item(name)).is_err());
        }
        assert!(registry(&format!("{0},{0}", item("dup"))).is_err());
        assert!(
            registry(
                &(0..17)
                    .map(|n| item(&n.to_string()))
                    .collect::<Vec<_>>()
                    .join(",")
            )
            .is_err()
        );
        let config = path.join("adapter_config.json");
        let mut value = serde_json::json!({"r":16,"lora_alpha":24,"use_rslora":true,
                                          "use_dora":false,"alpha_pattern":{},"rank_pattern":{}});
        fs::write(&config, value.to_string())?;
        let adapter = registry(&item("rs"))?.remove(0);
        assert_eq!(adapter.scaling, 6.);
        assert_eq!(
            serde_json::to_value(adapter)?,
            serde_json::json!({"name":"rs","slot_id":1,"rank":16,"alpha":24.0})
        );
        for key in ["use_dora", "alpha_pattern", "rank_pattern"] {
            let invalid = if key == "use_dora" {
                serde_json::json!(true)
            } else {
                serde_json::json!({"q_proj":8})
            };
            let saved = std::mem::replace(&mut value[key], invalid);
            fs::write(&config, value.to_string())?;
            assert!(
                registry(&item("bad"))
                    .err()
                    .unwrap()
                    .to_string()
                    .contains(key)
            );
            value[key] = saved;
        }
        fs::remove_dir_all(path)?;
        Ok(())
    }
}

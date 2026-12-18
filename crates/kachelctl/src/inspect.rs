//! `kachelctl inspect <model|file.gguf>`: what is in the GGUF, and how kachelctl configures it.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use config::Config;
use gguf::Value;
use serde_json::{Map, json};

use crate::Result;

#[derive(Debug, clap::Args)]
pub struct InspectArgs {
    /// Model id from models.toml, or a path to a .gguf file
    #[arg(add = crate::complete::models_or_files())]
    target: String,
    /// List every metadata key (arrays as type and length)
    #[arg(long)]
    all: bool,
}

pub fn inspect(cfg: &Config, args: InspectArgs, json_out: bool) -> Result<ExitCode> {
    let (model, file) = if cfg.registry.models.contains_key(&args.target) {
        let model = cfg.model(&args.target)?;
        let first = model.files[0].clone();
        (Some(model), first)
    } else {
        (None, PathBuf::from(&args.target))
    };
    let mut reader = gguf::Reader::open(&file)?;
    let mut kv: Vec<(String, Value)> = Vec::new();
    while let Some(pair) = reader.next_kv()? {
        kv.push(pair);
    }
    let get = |key: &str| kv.iter().find(|(k, _)| k == key).map(|(_, v)| v);
    let arch = get("general.architecture")
        .and_then(Value::as_str)
        .unwrap_or("?")
        .to_owned();
    let arch_key = |suffix: &str| get(&format!("{arch}.{suffix}"));

    let shards = shard_paths(&file, get("split.count").and_then(uint));
    let total: u64 = shards
        .iter()
        .filter_map(|p| std::fs::metadata(p).ok())
        .map(|m| m.len())
        .sum();
    let template = get("tokenizer.chat_template").and_then(Value::as_str);
    let sampling: Vec<(String, String)> = kv
        .iter()
        .filter_map(|(k, v)| Some((k.strip_prefix("general.sampling.")?.to_owned(), show(v))))
        .collect();

    let mut rows: Vec<(&str, String)> = Vec::new();
    rows.push(("file", file.display().to_string()));
    if shards.len() > 1 {
        rows.push((
            "shards",
            format!("{} files, {:.1} GB", shards.len(), total as f64 / 1e9),
        ));
    } else {
        rows.push(("size", format!("{:.1} GB", total as f64 / 1e9)));
    }
    let pinned: Vec<String> = shards
        .iter()
        .map(|p| match cfg.locked_file(p) {
            Some(locked) => format!(
                "{}@{}",
                locked.repo,
                &locked.revision[..12.min(locked.revision.len())]
            ),
            None => "not pinned".to_owned(),
        })
        .collect();
    if let Some(first) = pinned.first() {
        let same = pinned.iter().all(|p| p == first);
        rows.push(("lock", if same { first.clone() } else { pinned.join(", ") }));
    }
    let name = [get("general.name"), get("general.quantized_by")]
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect::<Vec<_>>()
        .join(", by ");
    if !name.is_empty() {
        rows.push(("name", name));
    }
    rows.push(("architecture", arch.clone()));
    let mut kind = Vec::new();
    if let Some(ft) = get("general.file_type").and_then(uint) {
        kind.push(format!("mostly {}", file_type(ft)));
    }
    if let Some(label) = get("general.size_label").and_then(Value::as_str) {
        kind.push(label.to_owned());
    }
    if !kind.is_empty() {
        rows.push(("type", kind.join(", ")));
    }
    if let Some(layers) = arch_key("block_count").and_then(uint) {
        let mtp = arch_key("nextn_predict_layers").and_then(uint).filter(|n| *n > 0);
        rows.push((
            "layers",
            match mtp {
                Some(n) => format!("{layers} (incl. {n} MTP)"),
                None => layers.to_string(),
            },
        ));
    }
    if let Some(experts) = arch_key("expert_count").and_then(uint) {
        let used = arch_key("expert_used_count")
            .and_then(uint)
            .map(|u| format!(", {u} active"))
            .unwrap_or_default();
        rows.push(("experts", format!("{experts}{used}")));
    }
    if let Some(heads) = arch_key("attention.head_count").and_then(uint) {
        let kv_heads = arch_key("attention.head_count_kv")
            .and_then(uint)
            .map(|h| format!(", {h} KV"))
            .unwrap_or_default();
        let hybrid = arch_key("full_attention_interval")
            .and_then(uint)
            .map(|n| format!("; full attention every {n}th layer, the others recurrent"))
            .unwrap_or_default();
        rows.push(("attention", format!("{heads} heads{kv_heads}{hybrid}")));
    }
    let native = arch_key("context_length").and_then(uint);
    let configured = model.as_ref().and_then(|m| m.capabilities.context);
    match (native, configured) {
        (Some(n), Some(c)) => rows.push(("context", format!("{n} native, {c} configured"))),
        (Some(n), None) => rows.push(("context", format!("{n} native"))),
        _ => {}
    }
    match template {
        Some(t) => rows.push((
            "chat template",
            format!(
                "{:.1} KB, sha256 {}",
                t.len() as f64 / 1024.0,
                &hub::sha256_bytes(t.as_bytes())[..12]
            ),
        )),
        None => rows.push(("chat template", "none".into())),
    }
    if !sampling.is_empty() {
        let s: Vec<String> = sampling.iter().map(|(k, v)| format!("{k} {v}")).collect();
        rows.push(("sampling (GGUF)", s.join(", ")));
    }
    if let Some(model) = &model {
        let (args, _) = cfg.launch_args(model, Some(&arch));
        let keys = [
            "temp",
            "top-p",
            "top-k",
            "min-p",
            "presence-penalty",
            "repeat-penalty",
        ];
        let s: Vec<String> = keys
            .iter()
            .filter_map(|k| args.get(*k).map(|v| format!("{k} {}", toml_show(v))))
            .collect();
        if !s.is_empty() {
            rows.push(("sampling (kachelctl)", s.join(", ")));
        }
        if let Some(mmproj) = &model.mmproj {
            rows.push(("mmproj", mmproj.display().to_string()));
        }
    }
    if let Some(license) = get("general.license").and_then(Value::as_str) {
        rows.push(("license", license.to_owned()));
    }

    if json_out {
        let mut out = Map::new();
        for (k, v) in &rows {
            out.insert((*k).to_owned(), json!(v));
        }
        if args.all {
            let meta: Map<String, serde_json::Value> =
                kv.iter().map(|(k, v)| (k.clone(), json_value(v))).collect();
            out.insert("metadata".into(), serde_json::Value::Object(meta));
        }
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(ExitCode::SUCCESS);
    }
    if let Some(model) = &model {
        println!(
            "{}{}",
            crate::style::name(&model.id),
            model
                .description
                .as_deref()
                .map(|d| format!(": {d}"))
                .unwrap_or_default()
        );
    }
    let width = rows.iter().map(|(k, _)| k.len()).max().unwrap_or(0);
    for (k, v) in &rows {
        println!("  {}  {v}", crate::style::accent(format!("{k:width$}")));
    }
    if args.all {
        println!();
        for (k, v) in &kv {
            println!("  {k} = {}", show(v));
        }
    }
    Ok(ExitCode::SUCCESS)
}

/// All shard files of a split GGUF (`...-00001-of-00003.gguf`), else just `file`.
fn shard_paths(file: &Path, count: Option<u64>) -> Vec<PathBuf> {
    let name = file
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    match (count, name.find("-00001-of-")) {
        (Some(n), Some(pos)) if n > 1 => (1..=n)
            .map(|i| {
                let mut shard = name.clone();
                shard.replace_range(pos + 1..pos + 6, &format!("{i:05}"));
                file.with_file_name(shard)
            })
            .collect(),
        _ => vec![file.to_owned()],
    }
}

fn uint(v: &Value) -> Option<u64> {
    match v {
        Value::Uint(u) => Some(*u),
        Value::Int(i) => u64::try_from(*i).ok(),
        _ => None,
    }
}

fn show(v: &Value) -> String {
    match v {
        Value::Uint(u) => u.to_string(),
        Value::Int(i) => i.to_string(),
        // Most floats come from f32: print them at f32 precision (0.95, not 0.949999988).
        Value::Float(f) => (*f as f32).to_string(),
        Value::Bool(b) => b.to_string(),
        Value::String(s) if s.len() > 80 => format!(
            "{:?}… ({} chars)",
            s.chars().take(60).collect::<String>(),
            s.len()
        ),
        Value::String(s) => format!("{s:?}"),
        Value::Array { elem_type, len } => format!("[{} x {len}]", type_name(*elem_type)),
    }
}

fn json_value(v: &Value) -> serde_json::Value {
    match v {
        Value::Uint(u) => json!(u),
        Value::Int(i) => json!(i),
        Value::Float(f) => json!(*f as f32),
        Value::Bool(b) => json!(b),
        Value::String(s) => json!(s),
        Value::Array { elem_type, len } => json!({ "array": type_name(*elem_type), "len": len }),
    }
}

fn toml_show(v: &toml::Value) -> String {
    match v {
        toml::Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn type_name(t: u32) -> &'static str {
    match t {
        0 => "u8",
        1 => "i8",
        2 => "u16",
        3 => "i16",
        4 => "u32",
        5 => "i32",
        6 => "f32",
        7 => "bool",
        8 => "string",
        9 => "array",
        10 => "u64",
        11 => "i64",
        12 => "f64",
        _ => "?",
    }
}

/// `general.file_type` (llama_ftype) as the quant name.
fn file_type(ft: u64) -> String {
    let name = match ft {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        36 => "TQ1_0",
        37 => "TQ2_0",
        38 => "MXFP4_MOE",
        _ => return format!("file_type {ft}"),
    };
    name.to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shards() {
        let f = Path::new("/m/Q-00001-of-00003.gguf");
        assert_eq!(
            shard_paths(f, Some(3)),
            [
                "/m/Q-00001-of-00003.gguf",
                "/m/Q-00002-of-00003.gguf",
                "/m/Q-00003-of-00003.gguf"
            ]
            .map(PathBuf::from)
        );
        assert_eq!(
            shard_paths(Path::new("/m/a.gguf"), None),
            [PathBuf::from("/m/a.gguf")]
        );
    }
}

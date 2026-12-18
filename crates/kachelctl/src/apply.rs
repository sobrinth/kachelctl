//! `bench --apply`: write measured settings into models.toml as a reviewable diff (comments are kept).
//!
//! After writing, the config is loaded again and the model must resolve to exactly the args the winning variant
//! ran with; otherwise (e.g. the value is inherited from a parent entry) the file is restored.

use backend::Tool;
use config::Config;
use toml_edit::{DocumentMut, Item, TableLike};
use tracing::warn;

use crate::{Error, Result, launch};

pub fn apply(cfg: &Config, id: &str, sets: &[String]) -> Result<()> {
    let expected = launch::prepare(cfg, id, Tool::Server, true, sets)?;
    let path = cfg.dir.join("models.toml");
    let io = |source| Error::Io {
        context: format!("models.toml ({})", path.display()),
        source,
    };
    let old = std::fs::read_to_string(&path).map_err(io)?;
    let mut doc: DocumentMut = old
        .parse()
        .map_err(|e| Error::Refused(format!("models.toml: {e}")))?;
    let entry = doc
        .get_mut("models")
        .and_then(|m| m.get_mut(id))
        .and_then(Item::as_table_like_mut)
        .ok_or_else(|| Error::Refused(format!("[models.{id}] not found in models.toml")))?;
    for set in sets {
        let (key, value) = launch::parse_set(set)?;
        let (section, key) = if key == "ctx-size" {
            ("capabilities", "context".to_owned())
        } else {
            ("args", key)
        };
        let table = section_mut(entry, section);
        match value {
            Some(value) => set_keeping_decor(table, &key, to_edit(&key, &value)?),
            None => {
                table.remove(&key);
            }
        }
    }
    let new = doc.to_string();
    if new == old {
        println!("models.toml already has these values");
        return Ok(());
    }
    std::fs::write(&path, &new).map_err(io)?;

    let verify = Config::load(&cfg.dir)
        .map_err(Error::from)
        .and_then(|c| launch::prepare(&c, id, Tool::Server, true, &[]));
    match verify {
        Ok(p) if p.args == expected.args => {}
        result => {
            std::fs::write(&path, &old).map_err(io)?;
            let why = match result {
                Ok(_) => "the model would not resolve to the measured args (inherited from a parent entry?)"
                    .to_owned(),
                Err(e) => e.to_string(),
            };
            return Err(Error::Refused(format!("--apply: models.toml restored: {why}")));
        }
    }
    println!(
        "\n{}models.toml [models.{}] updated (review, then commit):",
        crate::style::pick("📝 ", ""),
        crate::style::name(id)
    );
    let old_lines: Vec<&str> = old.lines().collect();
    let new_lines: Vec<&str> = new.lines().collect();
    for line in old_lines.iter().filter(|l| !new_lines.contains(l)) {
        println!("  {}", crate::style::bad(format!("- {line}")));
    }
    for line in new_lines.iter().filter(|l| !old_lines.contains(l)) {
        println!("  {}", crate::style::good(format!("+ {line}")));
    }
    warn!("comments next to changed values may now be outdated");
    Ok(())
}

/// `args` / `capabilities` of the entry, created as a sub-table if missing (inline tables stay inline).
fn section_mut<'a>(entry: &'a mut dyn TableLike, section: &str) -> &'a mut dyn TableLike {
    if entry.get(section).and_then(Item::as_table_like).is_none() {
        entry.insert(section, toml_edit::table());
    }
    match entry.get_mut(section).and_then(Item::as_table_like_mut) {
        Some(table) => table,
        None => unreachable_table(),
    }
}

#[allow(clippy::panic)]
fn unreachable_table() -> ! {
    // section_mut just inserted a table under this key.
    panic!("inserted table vanished")
}

/// Replaces the value in place (the key keeps its leading comment lines, the value its trailing comment).
fn set_keeping_decor(table: &mut dyn TableLike, key: &str, mut value: toml_edit::Value) {
    if let Some(old) = table.get_mut(key).and_then(Item::as_value_mut) {
        *value.decor_mut() = old.decor().clone();
        *old = value;
        return;
    }
    table.insert(key, Item::Value(value));
}

fn to_edit(key: &str, value: &toml::Value) -> Result<toml_edit::Value> {
    Ok(match value {
        toml::Value::String(s) => s.as_str().into(),
        toml::Value::Integer(i) => (*i).into(),
        toml::Value::Float(f) => (*f).into(),
        toml::Value::Boolean(b) => (*b).into(),
        _ => return Err(Error::Refused(format!("--apply: {key}: only scalar values"))),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scratch config: no model files or builds, which `prepare` tolerates in dry-run mode.
    fn scratch(models: &str) -> std::result::Result<std::path::PathBuf, Box<dyn std::error::Error>> {
        let dir = std::env::temp_dir().join(format!("kachel-apply-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        std::fs::write(
            dir.join("harness.toml"),
            "models_dir = \"/nonexistent\"\ndefault_model = \"base\"\n[builds.stable]\nbin = \"/nonexistent\"\n",
        )?;
        std::fs::write(dir.join("models.toml"), models)?;
        Ok(dir)
    }

    #[test]
    fn applies_and_verifies() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let models = "[models.base]\nfiles = [\"a.gguf\"]\nfamily = \"x\"\ncapabilities = { context = 4096 }\n\
                      [models.base.args]\nn-cpu-moe = 31   # tuned\n\n\
                      [models.child]\ninherits = \"base\"\n";
        let dir = scratch(models)?;
        let cfg = Config::load(&dir)?;
        apply(&cfg, "base", &["n-cpu-moe=29".into(), "ctx-size=8192".into()])?;
        let text = std::fs::read_to_string(dir.join("models.toml"))?;
        assert!(text.contains("n-cpu-moe = 29   # tuned"), "{text}");
        assert!(text.contains("context = 8192"), "{text}");
        // Removing an inherited arg cannot be expressed in the child: refused, file restored.
        let cfg = Config::load(&dir)?;
        assert!(apply(&cfg, "child", &["n-cpu-moe=".into()]).is_err());
        assert_eq!(std::fs::read_to_string(dir.join("models.toml"))?, text);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn edits_keep_comments() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let mut doc: DocumentMut = "[models.a.args]\nn-cpu-moe = 31   # tuned\n# about load-mode\nload-mode = \"none\"\n# about mtp\nspec-type = \"draft-mtp\"\n\n[models.b]\nargs = { x = 1 }\n"
            .parse()?;
        let a = doc["models"]["a"].as_table_like_mut().ok_or("a")?;
        let args = section_mut(a, "args");
        set_keeping_decor(args, "n-cpu-moe", 30.into());
        set_keeping_decor(args, "spec-type", "draft-mtp,ngram-mod".into());
        args.remove("load-mode");
        let b = doc["models"]["b"].as_table_like_mut().ok_or("b")?;
        set_keeping_decor(section_mut(b, "args"), "y", "q8_0".into());
        set_keeping_decor(section_mut(b, "capabilities"), "context", 65536.into());
        let out = doc.to_string();
        assert!(out.contains("n-cpu-moe = 30   # tuned\n"), "{out}");
        assert!(
            out.contains("# about mtp\nspec-type = \"draft-mtp,ngram-mod\"\n"),
            "{out}"
        );
        assert!(!out.contains("load-mode"), "{out}");
        assert!(
            out.contains("args = { x = 1 , y = \"q8_0\" }") || out.contains("args = { x = 1, y = \"q8_0\" }"),
            "{out}"
        );
        assert!(out.contains("[models.b.capabilities]\ncontext = 65536"), "{out}");
        Ok(())
    }
}

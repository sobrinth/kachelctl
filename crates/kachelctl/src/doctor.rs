//! `kachelctl doctor`: is this machine able to build and run the configured llama.cpp builds?

use std::process::ExitCode;

use backend::{LlamaCpp, Tool, build::tool_versions};
use config::{BuildLocation, Config};
use serde::Serialize;

use crate::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
enum Level {
    Ok,
    Warning,
    Error,
}

#[derive(Debug, Serialize)]
struct Finding {
    level: Level,
    id: &'static str,
    message: String,
}

#[derive(Default)]
struct Report(Vec<Finding>);

impl Report {
    fn add(&mut self, level: Level, id: &'static str, message: impl Into<String>) {
        self.0.push(Finding {
            level,
            id,
            message: message.into(),
        });
    }
}

/// Is this kachelctl binary built from the current source? Only checked while the repo it was built from
/// still exists (has `crates/kachelctl`); a separately distributed binary has nothing to compare to.
fn check_self(r: &mut Report) {
    let version = env!("KACHELCTL_VERSION");
    let commit = env!("KACHELCTL_GIT_COMMIT");
    let dirty = !env!("KACHELCTL_GIT_DIRTY").is_empty();
    let repo = std::path::Path::new(env!("KACHELCTL_SOURCE_DIR"));
    if commit.is_empty() || !repo.join("crates/kachelctl").is_dir() {
        r.add(Level::Ok, "kachelctl.version", format!("kachelctl {version}"));
        return;
    }
    if dirty {
        r.add(
            Level::Ok,
            "kachelctl.version",
            format!("kachelctl {version}: built from uncommitted changes, not compared with the source"),
        );
        return;
    }
    // Differences between the build commit and the working tree, in the tool's sources only.
    let diff = std::process::Command::new("git")
        .arg("-C")
        .arg(repo)
        .args([
            "diff",
            "--quiet",
            commit,
            "--",
            "crates",
            "Cargo.toml",
            "Cargo.lock",
        ])
        .stderr(std::process::Stdio::null())
        .status();
    match diff.map(|s| s.code()) {
        Ok(Some(0)) => r.add(
            Level::Ok,
            "kachelctl.version",
            format!("kachelctl {version}, up to date with the source"),
        ),
        Ok(Some(1)) => r.add(
            Level::Warning,
            "kachelctl.stale",
            format!(
                "kachelctl {version} is older than the source in {}: cargo install --path crates/kachelctl",
                repo.display()
            ),
        ),
        _ => r.add(
            Level::Warning,
            "kachelctl.unknown-commit",
            format!("kachelctl {version}: its commit is not in {}", repo.display()),
        ),
    }
}

/// llama.cpp processes holding more VRAM than this are worth a warning.
const BUSY_MIB: u64 = 256;

pub fn doctor(cfg: &Config, json: bool) -> Result<ExitCode> {
    let mut r = Report::default();
    check_self(&mut r);
    let settings = &cfg.harness.llama_cpp;
    let host = crate::build::host_compiler(settings);
    let tools = tool_versions(&settings.cuda_home, host.as_deref());

    match &tools.git {
        Some(v) => r.add(Level::Ok, "tool.git", format!("git {v}")),
        None => r.add(Level::Error, "tool.git-missing", "git not found"),
    }
    match &tools.cmake {
        Some(v) => r.add(Level::Ok, "tool.cmake", format!("cmake {v}")),
        None => r.add(
            Level::Error,
            "tool.cmake-missing",
            "cmake not found (sudo pacman -S cmake)",
        ),
    }
    match &tools.nvcc {
        Some(v) => r.add(
            Level::Ok,
            "cuda.nvcc",
            match &tools.cuda {
                Some(pkg) => format!("nvcc {v}, package {pkg} ({})", settings.cuda_home.display()),
                None => format!("nvcc {v} ({})", settings.cuda_home.display()),
            },
        ),
        None => r.add(
            Level::Error,
            "cuda.nvcc-missing",
            format!(
                "no nvcc in {}/bin (sudo pacman -S cuda)",
                settings.cuda_home.display()
            ),
        ),
    }
    match &tools.cxx {
        Some(v) => r.add(
            Level::Ok,
            "cuda.host-compiler",
            format!(
                "host compiler {} {v}",
                host.as_deref().unwrap_or(std::path::Path::new("g++")).display()
            ),
        ),
        None => r.add(
            Level::Error,
            "cuda.host-compiler-missing",
            "host compiler for nvcc not found",
        ),
    }

    let gpu = match crate::gpu::probe() {
        Ok(gpu) => {
            r.add(Level::Ok, "gpu.driver", format!("NVIDIA driver {}", gpu.driver));
            if gpu.devices.is_empty() {
                r.add(Level::Error, "gpu.none", "NVML sees no GPU");
            }
            for d in &gpu.devices {
                r.add(
                    Level::Ok,
                    "gpu.device",
                    format!(
                        "{} (sm_{}): {} of {} MiB free",
                        d.name, d.arch, d.free_mib, d.total_mib
                    ),
                );
                for p in &d.processes {
                    let used = p.used_mib.unwrap_or(0);
                    if p.name.starts_with("llama") && used >= BUSY_MIB {
                        r.add(
                            Level::Warning,
                            "gpu.llama-running",
                            format!(
                                "{} (pid {}) holds {used} MiB: a second model may not fit, benchmarks are off",
                                p.name, p.pid
                            ),
                        );
                    }
                }
            }
            Some(gpu)
        }
        Err(e) => {
            r.add(Level::Error, "gpu.driver-missing", e);
            None
        }
    };
    let archs: Vec<u32> = gpu
        .iter()
        .flat_map(|g| g.devices.iter().map(|d| d.arch))
        .collect();

    for (name, build) in &cfg.harness.builds {
        if let Some(flag) = build
            .cmake
            .iter()
            .find_map(|f| f.strip_prefix("-DCMAKE_CUDA_ARCHITECTURES="))
        {
            let listed: Vec<&str> = flag.split([';', ',']).collect();
            let covered = |arch: &u32| {
                listed
                    .iter()
                    .any(|a| matches!(*a, "native" | "all" | "all-major") || a.starts_with(&arch.to_string()))
            };
            if let Some(arch) = archs.iter().find(|a| !covered(a)) {
                r.add(
                    Level::Error,
                    "build.arch-mismatch",
                    format!("{name}: CMAKE_CUDA_ARCHITECTURES={flag} does not include this GPU (sm_{arch})"),
                );
            }
        }

        let location = match cfg.build_location(name) {
            Ok(location) => location,
            Err(e) => {
                r.add(Level::Error, "build.not-pinned", format!("{name}: {e}"));
                continue;
            }
        };
        if let BuildLocation::Unmanaged { bin } = &location {
            r.add(
                Level::Warning,
                "build.unmanaged",
                format!("{name}: not pinned, uses {}", bin.display()),
            );
        }
        let bin = location.bin();
        let backend = LlamaCpp::new(&bin);
        if backend.require(Tool::Server).is_err() {
            r.add(
                Level::Error,
                "build.not-built",
                format!(
                    "{name}: no llama-server in {} (run `kachelctl build`)",
                    bin.display()
                ),
            );
            continue;
        }
        match backend.version() {
            Ok(version) => {
                let shown = format!(
                    "build {}, commit {}",
                    version.build.map(|b| b.to_string()).unwrap_or_else(|| "?".into()),
                    version.commit.as_deref().unwrap_or("?")
                );
                match &location {
                    BuildLocation::Managed { commit, .. } if !version.matches(commit) => r.add(
                        Level::Error,
                        "build.commit-mismatch",
                        format!("{name}: binary is {shown}, lock says {commit}"),
                    ),
                    _ => r.add(
                        Level::Ok,
                        "build.version",
                        format!("{name}: {shown} ({})", bin.display()),
                    ),
                }
            }
            Err(e) => r.add(Level::Error, "build.broken", format!("{name}: {e}")),
        }
        match backend.missing_libs(Tool::Server) {
            Ok(missing) if !missing.is_empty() => r.add(
                Level::Error,
                "build.missing-libs",
                format!(
                    "{name}: {} not found (CUDA toolkit changed since the build? kachelctl build --force)",
                    missing.join(", ")
                ),
            ),
            Ok(_) => {}
            Err(e) => r.add(Level::Warning, "build.ldd-failed", format!("{name}: {e}")),
        }
        if let (BuildLocation::Managed { .. }, Some(locked)) = (&location, cfg.lock.builds.get(name)) {
            let drift: Vec<String> = [
                ("nvcc", &locked.nvcc, &tools.nvcc),
                ("cuda package", &locked.cuda, &tools.cuda),
                ("host compiler", &locked.cxx, &tools.cxx),
            ]
            .into_iter()
            .filter_map(|(tool, then, now)| match (then, now) {
                (Some(then), Some(now)) if then != now => Some(format!("{tool} {then} -> {now}")),
                _ => None,
            })
            .collect();
            if !drift.is_empty() {
                r.add(
                    Level::Warning,
                    "build.toolchain-drift",
                    format!(
                        "{name}: {} since the build (kachelctl build --force to rebuild)",
                        drift.join(", ")
                    ),
                );
            }
        }
        match backend.list_devices() {
            Ok(devices) if devices.iter().any(|d| d.starts_with("CUDA")) => {
                r.add(
                    Level::Ok,
                    "build.devices",
                    format!("{name}: {}", devices.join("; ")),
                );
            }
            Ok(devices) => r.add(
                Level::Error,
                "build.no-cuda-device",
                format!(
                    "{name}: llama-server sees no CUDA device ({})",
                    if devices.is_empty() {
                        "none".to_owned()
                    } else {
                        devices.join("; ")
                    }
                ),
            ),
            Err(e) => r.add(Level::Error, "build.broken", format!("{name}: {e}")),
        }
    }

    let errors = r.0.iter().filter(|f| f.level == Level::Error).count();
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({ "errors": errors, "findings": r.0 }))?
        );
    } else {
        for f in &r.0 {
            let (level, message) = match f.level {
                Level::Ok => ("ok", f.message.clone()),
                Level::Warning => ("warning", crate::style::warn(&f.message)),
                Level::Error => ("error", crate::style::bad(&f.message)),
            };
            println!(
                "{} {} {message}",
                crate::style::level(level),
                crate::style::dim(format!("[{}]", f.id))
            );
        }
        if crate::style::out() {
            let warnings = r.0.iter().filter(|f| f.level == Level::Warning).count();
            println!("\n{}", summary(r.0.len(), errors, warnings));
        }
    }
    Ok(if errors > 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    })
}

/// Closing line on a terminal: counts, coloured by the worst finding.
pub(crate) fn summary(total: usize, errors: usize, warnings: usize) -> String {
    use crate::style;
    let text = format!(
        "{}: {}, {}",
        style::count(total, "check"),
        style::count(errors, "error"),
        style::count(warnings, "warning")
    );
    if errors > 0 {
        format!("💥 {}", style::bad(text))
    } else if warnings > 0 {
        format!("👀 {}", style::warn(text))
    } else {
        format!("🚀 {}", style::good(text))
    }
}

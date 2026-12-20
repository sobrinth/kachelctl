//! Machine context stored with every measurement: what could explain a difference between two runs.

use std::path::Path;

use config::Config;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Machine {
    pub kernel: Option<String>,
    pub driver: Option<String>,
    /// CUDA package (runtime libraries the binaries load).
    pub cuda: Option<String>,
    pub gpu: Option<String>,
    pub power_limit_w: Option<u32>,
    /// Free VRAM before the server started.
    pub vram_free_mib: Option<u64>,
    pub governor: Option<String>,
    pub epp: Option<String>,
    /// AMD X3D scheduling preference (`frequency` | `cache`).
    pub x3d_mode: Option<String>,
    pub kachelctl: String,
}

pub fn probe(cfg: &Config) -> Machine {
    let gpu = crate::gpu::probe().ok();
    let device = gpu.as_ref().and_then(|g| g.devices.first());
    let settings = &cfg.harness.llama_cpp;
    let tools = backend::build::tool_versions(
        &config::expand_home(&settings.cuda_home),
        crate::build::host_compiler(settings).as_deref(),
    );
    Machine {
        kernel: nix::sys::utsname::uname()
            .ok()
            .map(|u| u.release().to_string_lossy().into_owned()),
        driver: gpu.as_ref().map(|g| g.driver.clone()),
        cuda: tools.cuda,
        gpu: device.map(|d| d.name.clone()),
        power_limit_w: device.and_then(|d| d.power_limit_w),
        vram_free_mib: device.map(|d| d.free_mib),
        governor: read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        epp: read("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference"),
        x3d_mode: x3d_mode(),
        kachelctl: env!("KACHELCTL_VERSION").to_owned(),
    }
}

fn read(path: impl AsRef<Path>) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

fn x3d_mode() -> Option<String> {
    let dir = std::fs::read_dir("/sys/bus/platform/drivers/amd_x3d_vcache").ok()?;
    dir.flatten().find_map(|e| read(e.path().join("amd_x3d_mode")))
}

/// Differences worth pointing out between two runs (field: old -> new).
pub fn diff(old: &Machine, new: &Machine) -> Vec<String> {
    let mut out = Vec::new();
    let mut cmp = |name: &str, a: &Option<String>, b: &Option<String>| {
        if a != b {
            out.push(format!(
                "{name} {} -> {}",
                a.as_deref().unwrap_or("?"),
                b.as_deref().unwrap_or("?")
            ));
        }
    };
    cmp("kernel", &old.kernel, &new.kernel);
    cmp("driver", &old.driver, &new.driver);
    cmp("cuda", &old.cuda, &new.cuda);
    cmp("governor", &old.governor, &new.governor);
    cmp("epp", &old.epp, &new.epp);
    cmp("x3d", &old.x3d_mode, &new.x3d_mode);
    cmp(
        "power limit",
        &old.power_limit_w.map(|w| format!("{w} W")),
        &new.power_limit_w.map(|w| format!("{w} W")),
    );
    out
}

/// UTC timestamp, RFC 3339 (`2026-12-15T10:31:07Z`).
pub fn now_utc() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format_utc(secs)
}

fn format_utc(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // Civil from days (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

/// The inverse of [`format_utc`]: `YYYY-MM-DDTHH:MM:SSZ` back to epoch seconds (`None` for
/// anything else). Only the exact format this crate writes is accepted.
pub fn parse_utc(s: &str) -> Option<u64> {
    let b = s.as_bytes();
    if b.len() != 20
        || b[4] != b'-'
        || b[7] != b'-'
        || b[10] != b'T'
        || b[13] != b':'
        || b[16] != b':'
        || b[19] != b'Z'
    {
        return None;
    }
    let num = |from: usize, len: usize| -> Option<i64> {
        std::str::from_utf8(&b[from..from + len]).ok()?.parse().ok()
    };
    let year = num(0, 4)?;
    let month = num(5, 2)?;
    let day = num(8, 2)?;
    let hour = num(11, 2)?;
    let minute = num(14, 2)?;
    let second = num(17, 2)?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) || hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    // Days from civil (Howard Hinnant's algorithm, the inverse of format_utc's).
    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if month > 2 { month - 3 } else { month + 9 }) + 2) / 5 + day - 1;
    let dob = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + dob - 719_468;
    if days < 0 {
        return None;
    }
    Some(days as u64 * 86_400 + hour as u64 * 3600 + minute as u64 * 60 + second as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utc() {
        assert_eq!(format_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_utc(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(format_utc(1_797_330_000), "2026-12-15T10:20:00Z");
    }

    #[test]
    fn utc_roundtrips() {
        for secs in [0, 951_782_400, 1_797_330_000, 1_766_359_466, 4_102_444_800] {
            assert_eq!(parse_utc(&format_utc(secs)), Some(secs), "{secs}");
        }
        assert_eq!(parse_utc("2026-12-15T10:20:00"), None); // no zone
        assert_eq!(parse_utc("2026-13-15T10:20:00Z"), None); // month 13
        assert_eq!(parse_utc("2026-12-32T10:20:00Z"), None); // day 32 (not checked against the month)
        assert_eq!(parse_utc("not a time"), None);
        assert_eq!(parse_utc(""), None);
    }
}

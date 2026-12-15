//! NVIDIA GPU state via NVML (dlopens the driver's libnvidia-ml at runtime).

use nvml_wrapper::Nvml;
use nvml_wrapper::enums::device::UsedGpuMemory;

const MIB: u64 = 1024 * 1024;

#[derive(Debug, Clone, serde::Serialize)]
pub struct GpuState {
    pub driver: String,
    pub devices: Vec<Device>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Device {
    pub name: String,
    /// Compute capability as in CMAKE_CUDA_ARCHITECTURES (12.0 → 120).
    pub arch: u32,
    pub total_mib: u64,
    pub free_mib: u64,
    /// Enforced power limit in watts.
    pub power_limit_w: Option<u32>,
    pub processes: Vec<GpuProcess>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct GpuProcess {
    pub pid: u32,
    pub name: String,
    pub used_mib: Option<u64>,
}

/// Reads driver and devices. The error is a message for the user (no driver, no GPU, ...).
pub fn probe() -> Result<GpuState, String> {
    let nvml = Nvml::init().map_err(|e| format!("NVML init failed ({e}): is the NVIDIA driver loaded?"))?;
    let driver = nvml
        .sys_driver_version()
        .map_err(|e| format!("driver version: {e}"))?;
    let count = nvml.device_count().map_err(|e| format!("device count: {e}"))?;
    let mut devices = Vec::new();
    for index in 0..count {
        let device = nvml
            .device_by_index(index)
            .map_err(|e| format!("device {index}: {e}"))?;
        let memory = device
            .memory_info()
            .map_err(|e| format!("device {index} memory: {e}"))?;
        let arch = device
            .cuda_compute_capability()
            .map(|cc| u32::try_from(cc.major * 10 + cc.minor).unwrap_or(0))
            .unwrap_or(0);
        let processes = device
            .running_compute_processes()
            .unwrap_or_default()
            .into_iter()
            .map(|p| GpuProcess {
                pid: p.pid,
                name: process_name(p.pid),
                used_mib: match p.used_gpu_memory {
                    UsedGpuMemory::Used(bytes) => Some(bytes / MIB),
                    UsedGpuMemory::Unavailable => None,
                },
            })
            .collect();
        devices.push(Device {
            name: device.name().unwrap_or_else(|_| format!("GPU {index}")),
            arch,
            total_mib: memory.total / MIB,
            free_mib: memory.free / MIB,
            power_limit_w: device.enforced_power_limit().ok().map(|mw| mw / 1000),
            processes,
        });
    }
    Ok(GpuState { driver, devices })
}

fn process_name(pid: u32) -> String {
    std::fs::read_to_string(format!("/proc/{pid}/comm"))
        .map(|s| s.trim().to_owned())
        .unwrap_or_else(|_| "?".into())
}

//! A llama-server in the background, for measurements (`bench`, `quality --prompts`).
//!
//! Unlike `serve`, the output goes to a log file and kachelctl talks to the server itself. The child runs in its
//! own process group; dropping the handle kills the group, so an aborted measurement leaves nothing behind.

use std::path::{Path, PathBuf};
use std::process::ExitStatus;
use std::time::{Duration, Instant};

use nix::sys::signal::{Signal, killpg};
use nix::unistd::Pid;
use tokio::process::{Child, Command};

use crate::supervise::{healthy, occupied};
use crate::{Error, Result};

pub struct Background {
    child: Child,
    group: Option<Pid>,
    host: String,
    port: u16,
    pub log: PathBuf,
}

/// Why a server did not become ready.
#[derive(Debug)]
pub enum StartFailure {
    Exited { status: ExitStatus, tail: String },
    Timeout,
}

impl std::fmt::Display for StartFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StartFailure::Exited { status, tail } => {
                write!(f, "llama-server exited during startup ({status}): {tail}")
            }
            StartFailure::Timeout => write!(f, "llama-server did not become healthy in time"),
        }
    }
}

impl Background {
    pub async fn start(program: &Path, argv: &[String], log: &Path, host: &str, port: u16) -> Result<Self> {
        if let Some(listener) = occupied(host, port).await {
            return Err(Error::Refused(format!(
                "port {port} is already in use ({listener})"
            )));
        }
        let io = |context: String| move |source| Error::Io { context, source };
        if let Some(dir) = log.parent() {
            std::fs::create_dir_all(dir).map_err(io(format!("creating {}", dir.display())))?;
        }
        let file = std::fs::File::create(log).map_err(io(format!("creating {}", log.display())))?;
        let err = file
            .try_clone()
            .map_err(io(format!("opening {}", log.display())))?;
        let child = Command::new(program)
            .args(argv)
            .process_group(0)
            .env_remove("NOTIFY_SOCKET")
            .stdin(std::process::Stdio::null())
            .stdout(file)
            .stderr(err)
            .kill_on_drop(true)
            .spawn()
            .map_err(io(format!("starting {}", program.display())))?;
        let group = child.id().map(|pid| Pid::from_raw(pid as i32));
        Ok(Background {
            child,
            group,
            host: host.to_owned(),
            port,
            log: log.to_owned(),
        })
    }

    pub fn pid(&self) -> Option<u32> {
        self.group.map(|p| p.as_raw() as u32)
    }

    /// Waits for `GET /health` == 200. Returns the load time.
    pub async fn wait_ready(&mut self, timeout: Duration) -> std::result::Result<Duration, StartFailure> {
        let started = Instant::now();
        loop {
            if let Some(status) = self.exited() {
                return Err(StartFailure::Exited {
                    status,
                    tail: self.log_tail(3),
                });
            }
            if healthy(&self.host, self.port).await {
                return Ok(started.elapsed());
            }
            if started.elapsed() > timeout {
                return Err(StartFailure::Timeout);
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    }

    /// `Some(status)` once the server has exited (crashed, e.g. out of memory under load).
    pub fn exited(&mut self) -> Option<ExitStatus> {
        self.child.try_wait().ok().flatten()
    }

    /// A short reason from the log: out of VRAM, else the last error-looking lines (else the last lines).
    pub fn log_tail(&self, lines: usize) -> String {
        let text = std::fs::read_to_string(&self.log).unwrap_or_default();
        if let Some(line) = text
            .lines()
            .find(|l| l.contains("cudaMalloc failed") || l.contains("out of memory"))
        {
            let what = line
                .split_once("allocating ")
                .map(|(_, rest)| rest)
                .unwrap_or(line.trim());
            return format!("out of VRAM ({what}); log {}", self.log.display());
        }
        let all: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
        let errors: Vec<&str> = all
            .iter()
            .copied()
            .filter(|l| l.contains(" E ") || l.to_lowercase().contains("error"))
            .collect();
        let pick = if errors.is_empty() { &all } else { &errors };
        pick[pick.len().saturating_sub(lines)..].join(" | ")
    }

    /// SIGINT to the group, SIGKILL after `grace`.
    pub async fn stop(mut self, grace: Duration) {
        if self.exited().is_some() {
            return;
        }
        self.signal(Signal::SIGINT);
        if tokio::time::timeout(grace, self.child.wait()).await.is_err() {
            self.signal(Signal::SIGKILL);
            let _ = self.child.wait().await;
        }
        self.group = None;
    }

    fn signal(&self, signal: Signal) {
        if let Some(group) = self.group {
            let _ = killpg(group, signal);
        }
    }
}

impl Drop for Background {
    fn drop(&mut self) {
        // kill_on_drop only reaches the direct child; llama-server has no children today, but be thorough.
        self.signal(Signal::SIGKILL);
    }
}

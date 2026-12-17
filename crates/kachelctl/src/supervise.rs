//! Foreground supervision of one llama-server (systemd-ready, see the ADR).
//!
//! The child runs in its own process group, so a terminal Ctrl+C reaches only kachelctl, which then
//! shuts the whole group down: the signal is forwarded, then SIGKILL after the grace period or on a
//! second signal. Readiness is `GET /health` == 200, reported with `sd_notify(READY=1)`.

use std::path::Path;
use std::process::{ExitCode, ExitStatus};
use std::time::{Duration, Instant};

use nix::sys::signal::{Signal, killpg};
use nix::unistd::Pid;
use sd_notify::NotifyState;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::process::{Child, Command};
use tokio::signal::unix::{SignalKind, signal};
use tracing::{error, info, warn};

use crate::{Error, Result};

const POLL: Duration = Duration::from_secs(1);
const HEALTH_REQUEST_TIMEOUT: Duration = Duration::from_secs(3);

pub struct Supervision<'a> {
    pub program: &'a Path,
    pub argv: &'a [String],
    pub health_host: &'a str,
    /// The port llama-server listens on: readiness and the free-port check (with the proxy, its
    /// internal port; `port` below is the client-facing port and only feeds the READY message).
    pub health_port: u16,
    pub port: u16,
    pub health_timeout: Duration,
    pub grace: Duration,
    pub name: &'a str,
}

enum Stop {
    Signal(Signal),
    HealthTimeout,
}

pub async fn run(s: Supervision<'_>) -> Result<ExitCode> {
    let io_err = |context: &str| {
        let context = context.to_owned();
        move |source| Error::Io { context, source }
    };
    let mut sigint = signal(SignalKind::interrupt()).map_err(io_err("SIGINT handler"))?;
    let mut sigterm = signal(SignalKind::terminate()).map_err(io_err("SIGTERM handler"))?;

    if let Some(listener) = occupied(s.health_host, s.health_port).await {
        return Err(Error::Refused(format!(
            "port {} is already in use ({listener})",
            s.health_port
        )));
    }

    let mut child = Command::new(s.program)
        .args(s.argv)
        .process_group(0)
        .env_remove("NOTIFY_SOCKET") // only kachelctl talks to systemd
        .stdin(std::process::Stdio::null())
        .spawn()
        .map_err(io_err(&format!("starting {}", s.program.display())))?;
    let Some(pid) = child.id() else {
        let status = child.wait().await.map_err(io_err("waiting for llama-server"))?;
        return Ok(exit_code(status));
    };
    let group = Pid::from_raw(pid as i32);
    notify(&[NotifyState::Status("loading model")]);

    let started = Instant::now();
    let mut ready = false;
    let mut poll = tokio::time::interval(POLL);
    let stop = loop {
        tokio::select! {
            status = child.wait() => {
                let status = status.map_err(io_err("waiting for llama-server"))?;
                if ready {
                    warn!("llama-server exited by itself: {status}");
                } else {
                    error!("llama-server exited during startup: {status}");
                }
                return Ok(exit_code(status));
            }
            _ = sigint.recv() => break Stop::Signal(Signal::SIGINT),
            _ = sigterm.recv() => break Stop::Signal(Signal::SIGTERM),
            _ = poll.tick(), if !ready => {
                if healthy(s.health_host, s.health_port).await {
                    ready = true;
                    info!("ready after {:.0?}", started.elapsed());
                    let status = format!("serving {} on port {}", s.name, s.port);
                    notify(&[NotifyState::Ready, NotifyState::Status(&status)]);
                } else if started.elapsed() > s.health_timeout {
                    error!("no healthy /health after {:?} (server.health_timeout_secs)", s.health_timeout);
                    break Stop::HealthTimeout;
                }
            }
        }
    };

    notify(&[NotifyState::Stopping]);
    let signal = match stop {
        Stop::Signal(sig) => {
            info!(
                "{sig}: stopping llama-server (grace {:?}, again to kill)",
                s.grace
            );
            sig
        }
        Stop::HealthTimeout => Signal::SIGTERM,
    };
    let status = shutdown(&mut child, group, signal, s.grace, &mut sigint, &mut sigterm).await?;
    info!("llama-server stopped: {status}");
    Ok(match stop {
        Stop::HealthTimeout => ExitCode::FAILURE,
        Stop::Signal(_) => exit_code(status),
    })
}

async fn shutdown(
    child: &mut Child,
    group: Pid,
    signal: Signal,
    grace: Duration,
    sigint: &mut tokio::signal::unix::Signal,
    sigterm: &mut tokio::signal::unix::Signal,
) -> Result<ExitStatus> {
    let wait_err = |source| Error::Io {
        context: "waiting for llama-server".into(),
        source,
    };
    send(group, signal);
    tokio::select! {
        status = child.wait() => return status.map_err(wait_err),
        _ = tokio::time::sleep(grace) => warn!("still running after {grace:?}: SIGKILL"),
        _ = sigint.recv() => warn!("second signal: SIGKILL"),
        _ = sigterm.recv() => warn!("second signal: SIGKILL"),
    }
    send(group, Signal::SIGKILL);
    child.wait().await.map_err(wait_err)
}

fn send(group: Pid, signal: Signal) {
    if let Err(e) = killpg(group, signal) {
        // ESRCH: the group is already gone.
        if e != nix::errno::Errno::ESRCH {
            warn!("sending {signal} to process group {group}: {e}");
        }
    }
}

fn notify(state: &[NotifyState<'_>]) {
    if let Err(e) = sd_notify::notify(state) {
        warn!("sd_notify: {e}");
    }
}

/// Exit code of kachelctl for a child status: its code, or 128 + signal like a shell.
fn exit_code(status: ExitStatus) -> ExitCode {
    use std::os::unix::process::ExitStatusExt;
    match (status.code(), status.signal()) {
        (Some(code), _) => ExitCode::from(u8::try_from(code).unwrap_or(1)),
        (None, Some(sig)) => ExitCode::from(u8::try_from(128 + sig).unwrap_or(1)),
        (None, None) => ExitCode::FAILURE,
    }
}

/// `Some(description)` if something already answers on the port.
pub async fn occupied(host: &str, port: u16) -> Option<String> {
    let connect = tokio::time::timeout(HEALTH_REQUEST_TIMEOUT, TcpStream::connect((host, port))).await;
    match connect {
        Ok(Ok(_)) if healthy(host, port).await => Some("a llama-server is already running there".into()),
        Ok(Ok(_)) => Some("something accepts connections".into()),
        _ => None,
    }
}

/// `GET /health` answered with 200.
pub async fn healthy(host: &str, port: u16) -> bool {
    let request = async {
        let mut stream = TcpStream::connect((host, port)).await?;
        let req = format!("GET /health HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n");
        stream.write_all(req.as_bytes()).await?;
        let mut buf = [0u8; 64];
        let n = stream.read(&mut buf).await?;
        Ok::<bool, std::io::Error>(status_is_ok(&buf[..n]))
    };
    matches!(
        tokio::time::timeout(HEALTH_REQUEST_TIMEOUT, request).await,
        Ok(Ok(true))
    )
}

fn status_is_ok(response: &[u8]) -> bool {
    let line = response.split(|&b| b == b'\r').next().unwrap_or_default();
    let mut parts = line.split(|&b| b == b' ');
    matches!((parts.next(), parts.next()), (Some(v), Some(b"200")) if v.starts_with(b"HTTP/1."))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_status_line() {
        assert!(status_is_ok(b"HTTP/1.1 200 OK\r\nContent-Length: 15\r\n"));
        assert!(!status_is_ok(b"HTTP/1.1 503 Service Unavailable\r\n"));
        assert!(!status_is_ok(b"SSH-2.0-OpenSSH"));
        assert!(!status_is_ok(b""));
    }
}
